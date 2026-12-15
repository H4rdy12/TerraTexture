"""
Shared helpers for the benchmark scripts: peak-memory units and the
machine-readable results file.

``benchmark_blend.py``, ``benchmark_derivatives.py`` and
``benchmark_strech.py`` each print a table. Passed ``--json PATH``, they
also merge their numbers into one JSON file (``benchmarks/results.json``
by convention), which ``docs/build_docs.py`` reads to draw the landing
page's "Rust core" charts. Each script only replaces its own kernels, so
the three can run in any order.

File layout::

    {
      "machine": {"description": "...", "os": "...", "python": "...", "logical_cpus": 4},
      "updated": "2026-12-15",
      "kernels": {
        "luminosity_blend": {
          "label": "Luminosity blend",
          "script": "benchmark_blend.py",
          "iterations": 10,
          "results": [
            {"size": 16, "numpy_ms": 0.1, "rust_ms": 0.01,
             "numpy_peak_mb": 41.2, "rust_peak_mb": 40.9},
            ...
          ]
        },
        ...
      }
    }
"""

from __future__ import annotations

import datetime
import json
import math
import os
import platform
import sys
from pathlib import Path

LABELS = {
    "luminosity_blend": "Luminosity blend",
    "soft_light": "Soft-light blend",
    "hillshade": "Hillshade",
    "stretch_std": "Contrast stretch",
    "curvatures": "Curvature",
}


def peak_rss_kb(ru_maxrss: int) -> int:
    """
    ``resource.getrusage().ru_maxrss`` in kilobytes on every platform.

    Linux reports kilobytes, but macOS reports bytes, so without this the
    tables read 1024x too high on a Mac.
    """
    return ru_maxrss // 1024 if sys.platform == "darwin" else ru_maxrss


def describe_machine(description: str | None) -> dict:
    """What the numbers were measured on: the given description plus OS details."""
    return {
        "description": description or platform.processor() or platform.machine(),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": platform.python_version(),
        "logical_cpus": os.cpu_count(),
    }


def _clean(value: float) -> float | None:
    return None if value is None or (isinstance(value, float) and math.isnan(value)) else round(value, 3)


class ResultsFile:
    """Collects one script's rows, then merges them into the JSON file."""

    def __init__(self, path: str | Path | None, script: str, iterations: int, machine: str | None) -> None:
        self.path = Path(path) if path else None
        self.script = script
        self.iterations = iterations
        self.machine = machine
        self.kernels: dict[str, list[dict]] = {}

    def add(self, kernel: str, size: int, numpy_ms: float, rust_ms: float | None,
            numpy_mb: float, rust_mb: float | None) -> None:
        self.kernels.setdefault(kernel, []).append({
            "size": size,
            "numpy_ms": _clean(numpy_ms),
            "rust_ms": _clean(rust_ms),
            "numpy_peak_mb": _clean(numpy_mb),
            "rust_peak_mb": _clean(rust_mb),
        })

    def write(self) -> None:
        if self.path is None:
            return
        data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        data["machine"] = describe_machine(self.machine or data.get("machine", {}).get("description"))
        data["updated"] = datetime.date.today().isoformat()
        kernels = data.setdefault("kernels", {})
        for name, rows in self.kernels.items():
            kernels[name] = {
                "label": LABELS.get(name, name),
                "script": self.script,
                "iterations": self.iterations,
                "results": rows,
            }
        self.path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
        print(f"Wrote {', '.join(self.kernels)} to {self.path}")
