#!/usr/bin/env python3
"""
Benchmark script for OpenMP 1D K-Means grayscale image segmentation.

Runs `build/kmeans_omp` across multiple thread counts, verifies byte-identical
segmented outputs against the 1-thread baseline, and reports mean/min/std time,
speedup, and parallel efficiency.
"""

import argparse
import csv
import filecmp
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

TIME_PATTERN = re.compile(
    r"Iterations=(\d+)\s*\|\s*Time=([0-9]+(?:\.[0-9]+)?)\s*ms"
)


def default_binary_path() -> Path:
    exe = "kmeans_omp.exe" if os.name == "nt" else "kmeans_omp"
    return Path("build") / exe


def run_once(binary: Path, image: Path, output: Path, k: int, threads: int) -> tuple[int, float]:
    cmd = [str(binary), str(image), str(output), str(k), str(threads)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed (exit {result.returncode}): {' '.join(cmd)}\n"
            f"stderr: {result.stderr.strip()}"
        )

    match = TIME_PATTERN.search(result.stdout)
    if not match:
        raise RuntimeError(
            f"Could not parse timing from output:\n{result.stdout}"
        )

    iterations = int(match.group(1))
    elapsed_ms = float(match.group(2))
    return iterations, elapsed_ms


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark kmeans_omp across different OpenMP thread counts."
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=Path("data/input/TA_provided.jpg"),
        help="Input image path (default: data/input/TA_provided.jpg)",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=3,
        help="Number of clusters K (default: 3)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8],
        help="Thread counts to benchmark (default: 1 2 4 8)",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=5,
        help="Measured runs per thread count (default: 5)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Warmup runs per thread count before measuring (default: 1)",
    )
    parser.add_argument(
        "--binary",
        type=Path,
        default=default_binary_path(),
        help="Path to kmeans_omp executable (default: build/kmeans_omp)",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Optional path to save results as CSV (e.g. data/output/omp_bench.csv)",
    )
    parser.add_argument(
        "--keep-outputs",
        action="store_true",
        help="Keep generated output PNGs in data/output/",
    )
    args = parser.parse_args()

    if not args.binary.exists():
        print(f"Error: binary not found at '{args.binary}'. Build first with: cmake --build build", file=sys.stderr)
        return 1
    if not args.image.exists():
        print(f"Error: input image not found at '{args.image}'.", file=sys.stderr)
        return 1
    if args.k <= 0 or args.runs <= 0 or any(t <= 0 for t in args.threads):
        print("Error: --k, --runs, and all --threads values must be positive.", file=sys.stderr)
        return 1

    out_dir = Path("data/output")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Ensure thread counts are unique and preserve order (put 1 first if present for baseline)
    thread_list = list(dict.fromkeys(args.threads))
    if 1 in thread_list:
        thread_list.remove(1)
        thread_list.insert(0, 1)

    print(f"Benchmarking {args.binary}")
    print(f"Image: {args.image} | K={args.k} | Threads={thread_list} | Warmup={args.warmup} | Runs={args.runs}\n")

    results = []
    baseline_output: Path | None = None
    baseline_mean_ms: float | None = None
    generated_files: list[Path] = []

    try:
        for t in thread_list:
            out_path = out_dir / f"_bench_omp_k{args.k}_t{t}.png"
            generated_files.append(out_path)

            for _ in range(args.warmup):
                run_once(args.binary, args.image, out_path, args.k, t)

            times_ms = []
            iterations = 0
            for _ in range(args.runs):
                iterations, elapsed_ms = run_once(args.binary, args.image, out_path, args.k, t)
                times_ms.append(elapsed_ms)

            mean_ms = statistics.mean(times_ms)
            min_ms = min(times_ms)
            std_ms = statistics.stdev(times_ms) if len(times_ms) > 1 else 0.0

            if baseline_output is None:
                baseline_output = out_path
                baseline_mean_ms = mean_ms
                exact_match = True
            else:
                exact_match = filecmp.cmp(baseline_output, out_path, shallow=False)

            speedup = baseline_mean_ms / mean_ms if mean_ms > 0 else 0.0
            efficiency = (speedup / t) * 100.0 if t > 0 else 0.0

            results.append(
                {
                    "threads": t,
                    "iterations": iterations,
                    "mean_ms": mean_ms,
                    "min_ms": min_ms,
                    "std_ms": std_ms,
                    "speedup": speedup,
                    "efficiency_pct": efficiency,
                    "exact_match": exact_match,
                }
            )
    finally:
        if not args.keep_outputs:
            for f in generated_files:
                if f.exists():
                    f.unlink()

    # Print formatted table
    header = (
        f"{'Threads':>7} | {'Iters':>5} | {'Mean (ms)':>10} | {'Min (ms)':>9} | "
        f"{'Std (ms)':>8} | {'Speedup':>8} | {'Efficiency':>10} | {'Match':>5}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        match_str = "OK" if r["exact_match"] else "DIFF!"
        print(
            f"{r['threads']:>7d} | {r['iterations']:>5d} | {r['mean_ms']:>10.3f} | "
            f"{r['min_ms']:>9.3f} | {r['std_ms']:>8.3f} | {r['speedup']:>7.2f}x | "
            f"{r['efficiency_pct']:>9.1f}% | {match_str:>5}"
        )

    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
        print(f"\nSaved CSV to {args.csv}")

    if any(not r["exact_match"] for r in results):
        print("\nWARNING: Output PNG mismatch detected across thread counts!", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
