# Data provenance and licenses

The test set mixes real recordings, synthetic speech and noise from three open sources plus a
published interview study. This file states what came from where, because a benchmark whose
provenance is unclear is not reproducible.

## Summary

- **133 samples** — real speakers: Mozilla **Common Voice** German (CC0)
- **66 samples** — synthetic speech: **Piper** TTS (MIT) and **VibeVoice** (MIT), for content
  categories that need controlled text (numbers, medical, legal, code-switching, fast speech)
- **4 samples** — calibration sentences (synthetic, ours)
- **4 samples** — excerpts from the **FQS** interview study (see below)
- **Noise beds** — **DEMAND** (CC-BY-4.0) for street, vehicle, cabin and babble channels

Each sample in `dataset/manifest.json` carries `quelle` (`cv`, `tts`, `calibration`, `fqs_de`,
`fqs_en`) and `source_path`, so the origin of any single row is inspectable.

## Common Voice German (CC0)

- Source: Mozilla Common Voice, German corpus (Mozilla Data Collective distribution).
- License: [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) — no attribution
  required, redistribution allowed.
- Usage: the `clean`, `akzent`, `kinder` categories and the base clips that are degraded into
  the channel categories (telephone, noise, codec, transport, broadcast, reverb, vintage).
- Citation: Ardila, R. et al. (2020). *Common Voice: A Massively-Multilingual Speech Corpus.*
  Proceedings of LREC 12.

## DEMAND (CC-BY-4.0)

- Source: **DEMAND** — A Collection of Multi-channel Recordings of Acoustic Noise in Diverse
  Environments, Zenodo record [1227121](https://zenodo.org/records/1227121).
- License: [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/) — attribution required.
- Attribution: Thiemann, J., Ito, N., & Vincent, E. (2013). *The Diverse Environments
  Multi-channel Acoustic Noise Database (DEMAND).*
- Usage: noise beds mixed under the clean clips for the `strassenlaerm`, `auto`, `oepnv`,
  `babble`, `flugzeug` and `hubschrauber` channels (SNR 8–10 dB).
- Note: the noise beds are *mixed*, not redistributed as separate files.

## Piper TTS (MIT) and VibeVoice (MIT)

- **Piper** ([rhasspy/piper](https://github.com/rhasspy/piper), MIT) with the German
  `de_DE-thorsten` voice, built on the public Thorsten-Voice corpus (CC0).
- **VibeVoice-Realtime-0.5B** (Microsoft, MIT) for the second (female) speaker.
- Usage: `zahlen`, `medizin`, `jura`, `mixed`, `schnell` and part of the announcement
  categories.
- Caveat: synthetic speech has no speaker variability. These categories test vocabulary,
  numbers and channel handling — not how a system copes with real people.

## FQS interview excerpts

- Source: Wollin-Giering, S. et al. (2024), *Forum: Qualitative Sozialforschung* 25(1),
  DOI [10.17169/fqs-25.1.4129](https://doi.org/10.17169/fqs-25.1.4129); audio and transcripts
  published as Zenodo record [10209813](https://zenodo.org/records/10209813).
- Usage: 4 excerpts (2 German, 2 English, ~102 s total) in categories `fqs_de` / `fqs_en`,
  to compare against the published accuracy of nine commercial transcription tools on the
  **same** audio.
- Limit: the excerpts are 16–45 s of interviews, not the full 5-minute interviews. The study's
  published accuracies refer to the full material. Treat these four samples as orientation,
  not as an acceptance criterion.
- License note: the study published this material itself with the participants' consent;
  check the Zenodo record for the exact terms before redistributing the audio further.

## What is *not* in this repository

- The held-out set (own recordings) — never published, never in results.
- Any model weights or container images. Bring your own endpoint.
- The original 2026 measurement infrastructure. `results/runs/` contains the per-sample
  values that were produced there, with the settings and hardware recorded.

## Audio format

16 kHz mono, 16-bit PCM WAV, uncompressed, so every system receives exactly the same bytes,
installed as `audio/<sample-id>.wav`. `dataset/SHA256SUMS` pins each file;
`polyschnack-bench fetch` (or `scripts/fetch_dataset.sh`) checks the archive hash and then
every file.

`source_path` in the manifest is the *original* file a sample was derived from — for the
Common Voice part that is still a `.mp3` name, because that is what the corpus ships. It
documents provenance; the file that is actually played is always `<id>.wav`.

Total audio: 1220.65 s (20.34 min) measured from the frame counts. Runs report
`audio_s: 1220.7` (sum, one decimal).
