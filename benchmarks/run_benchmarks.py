"""CLI runner for picasso synthetic unmixing benchmarks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

_BENCH_DIR = Path(__file__).resolve().parent
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

from scenarios import SUITE_REGISTRY, run_all_suites  # noqa: E402


DEFAULT_OUTPUT = _BENCH_DIR / "results" / "benchmark_results.json"


def _print_suite_summary(suite_key: str, records: list[dict[str, Any]], dur_s: float) -> None:
    res_mae = float(np.mean([r["residual_crosstalk_mae"] for r in records]))
    u_mae = float(np.mean([r["u_offdiag_mae"] for r in records]))
    pearson = float(np.mean([r["mean_pearson_r_after"] for r in records]))
    stalls = sum(1 for r in records if r["hit_max_iters"])
    print(
        f"[{suite_key}] {len(records):2d} runs in {dur_s:6.2f}s | "
        f"mean R_mae={res_mae:.4f} | mean U_mae={u_mae:.4f} | "
        f"mean r_after={pearson:.4f} | max_iter_stalls={stalls}",
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run realistic synthetic benchmarks for picasso spectral unmixing."
    )
    parser.add_argument(
        "--suites",
        nargs="+",
        default=["all"],
        help="Suite names to run (or 'all'). Use --list to inspect available suites.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Path to write JSON results (default: {DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available benchmark suites and exit.",
    )
    args = parser.parse_args(argv)

    if args.list:
        print("Available benchmark suites:")
        for key, (desc, _) in SUITE_REGISTRY.items():
            print(f"  - {key}: {desc}")
        return 0

    selected = None if args.suites == ["all"] else args.suites
    payload = run_all_suites(
        selected_suites=selected,
        progress_callback=_print_suite_summary,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    tmp_path.replace(out_path)

    meta = payload["metadata"]
    print(
        f"\nCompleted {meta['total_runs']} benchmark runs in {meta['total_runtime_s']:.2f}s. "
        f"Saved to {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
