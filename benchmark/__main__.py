"""Command line interface: ``python -m benchmark`` / ``polyschnack-bench``."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from . import __version__
from .aggregate import aggregate
from .client import Endpoint
from .fetch import DEFAULT_ARCHIVE_SHA256, DEFAULT_BASE, DEFAULT_TAG, fetch_dataset
from .report import write_report
from .runner import load_dataset, run_dataset

log = logging.getLogger("benchmark")


def load_endpoints(path: Path) -> list[Endpoint]:
    """Read an endpoint configuration file (JSON).

    ``[{"label": ..., "url": ..., "model": ..., "api_key_env": ...}]`` or
    ``{"endpoints": [...]}``. Unknown keys are passed through to ``Endpoint``.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    entries = data.get("endpoints") if isinstance(data, dict) else data
    if not isinstance(entries, list) or not entries:
        raise SystemExit(f"{path}: expected a non-empty list of endpoints")
    endpoints: list[Endpoint] = []
    for entry in entries:
        if "label" not in entry or "url" not in entry:
            raise SystemExit(f"{path}: every endpoint needs 'label' and 'url'")
        endpoints.append(Endpoint(**entry))
    return endpoints


def cmd_run(args: argparse.Namespace) -> int:
    endpoints = load_endpoints(args.endpoints)
    categories = {c.strip() for c in args.category.split(",")} if args.category else None
    written = run_dataset(
        args.dataset,
        endpoints,
        args.output_dir,
        limit=args.limit,
        categories=categories,
        include_inactive=args.include_inactive,
        gpu=args.gpu,
        price_usd_h=args.price,
        skip_health=args.skip_health,
        language=args.language,
        region=args.region,
        archive_sha256=args.archive_sha256,
    )
    for path in written:
        print(path)
    return 0


def cmd_aggregate(args: argparse.Namespace) -> int:
    summary = aggregate(args.runs, args.output)
    for index, batch in enumerate(summary["batches"], 1):
        dataset = batch["dataset"] or {}
        print(
            f"batch {index}: {dataset.get('n_samples', '?')} samples, "
            f"{batch['n_backends']} systems, test set {str(batch.get('dataset_key'))[:12]}"
        )
    print(f"written: {args.output / 'summary.md'}, {args.output / 'summary.json'}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    path = write_report(args.runs, args.output)
    print(path)
    return 0


def cmd_fetch(args: argparse.Namespace) -> int:
    result = fetch_dataset(
        args.dataset,
        tag=args.tag,
        base=args.base,
        archive_url=args.archive_url,
        archive_sha256=args.sha256,
    )
    print(f"dataset: {result.dataset}")
    print(f"audio files: {result.n_audio} ({result.audio_s / 60:.1f} min)")
    print(f"archive sha256: {result.archive_sha256}")
    print(f"manifest sha256: {result.manifest_sha256}")
    print(f"recorded {result.dataset / 'archive.sha256'}")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    dataset = load_dataset(args.dataset)
    counts: dict[str, int] = {}
    for sample in dataset.manifest.get("samples") or []:
        counts[sample.get("category") or "?"] = counts.get(sample.get("category") or "?", 0) + 1
    print(f"dataset {args.dataset} · manifest {dataset.manifest_sha256}")
    print(f"{'category':<20}{'samples':>8}")
    for category in sorted(counts):
        print(f"{category:<20}{counts[category]:>8}")
    print(f"{'total':<20}{sum(counts.values()):>8}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="polyschnack-bench",
        description="Reproducible German ASR benchmark (OpenAI-compatible endpoints).",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="per-sample logging")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="measure endpoints against the test set")
    run.add_argument("--dataset", type=Path, required=True, help="dir with manifest.json + audio/")
    run.add_argument("--endpoints", type=Path, required=True, help="endpoint config (JSON)")
    run.add_argument("--output-dir", type=Path, required=True, help="where run JSON files go")
    run.add_argument("--limit", type=int, default=None, help="use only the first N samples")
    run.add_argument("--category", default=None, help="comma separated category filter")
    run.add_argument("--include-inactive", action="store_true", help="also run status!=active samples")
    run.add_argument("--gpu", default="", help="GPU the endpoint ran on (published)")
    run.add_argument("--price", type=float, default=None, help="USD per GPU-hour (published)")
    run.add_argument("--region", default="", help="machine region (published)")
    run.add_argument(
        "--archive-sha256",
        default="",
        help="sha256 of the published dataset archive this audio matches (published)",
    )
    run.add_argument("--language", default="de", help="language hint sent to the API ('' to omit)")
    run.add_argument("--skip-health", action="store_true", help="do not probe /health first")
    run.set_defaults(func=cmd_run)

    agg = sub.add_parser("aggregate", help="build summary.json + summary.md from run files")
    agg.add_argument("--runs", type=Path, default=Path("results/runs"))
    agg.add_argument("--output", type=Path, default=Path("results"))
    agg.set_defaults(func=cmd_aggregate)

    rep = sub.add_parser("report", help="render a self-contained HTML report")
    rep.add_argument("--runs", type=Path, default=Path("results/runs"))
    rep.add_argument("--output", type=Path, default=Path("results/report.html"))
    rep.set_defaults(func=cmd_report)

    fet = sub.add_parser(
        "fetch", help="install the pinned test set (manifest, checksums, audio)"
    )
    fet.add_argument("--dataset", type=Path, default=Path("dataset"))
    fet.add_argument("--tag", default=DEFAULT_TAG, help="release tag of the audio archive")
    fet.add_argument(
        "--base",
        default=DEFAULT_BASE,
        help="URL of the folder with manifest.json + SHA256SUMS (raw or local mirror)",
    )
    fet.add_argument("--archive-url", default="", help="alternative URL for the audio archive")
    fet.add_argument("--sha256", default=DEFAULT_ARCHIVE_SHA256, help="expected archive sha256")
    fet.set_defaults(func=cmd_fetch)

    lst = sub.add_parser("list", help="show the categories of a dataset")
    lst.add_argument("--dataset", type=Path, default=Path("dataset"))
    lst.set_defaults(func=cmd_list)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stderr,
    )
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
