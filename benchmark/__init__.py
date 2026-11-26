"""PolySchnack Benchmark — reproducible German ASR evaluation.

Public, self-contained tooling around a pinned 207-sample test set with a
two-axis taxonomy (acoustic channel x speech content).

Typical use::

    polyschnack-bench run --dataset dataset \\
        --endpoints endpoints.json --output-dir results/runs/my-run
    polyschnack-bench aggregate --runs results/runs --output results
    polyschnack-bench report --runs results/runs --output results/report.html
"""

__version__ = "1.1.0"

TOOL_NAME = "polyschnack-benchmark"
