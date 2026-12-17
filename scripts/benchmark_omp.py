#!/usr/bin/env python3
"""
Benchmark script for OpenMP 1D K-Means grayscale image segmentation.

Runs `build/kmeans_omp` across multiple thread counts and OpenMP scheduling
policies (e.g. static, dynamic, dynamic:1024), verifies byte-identical outputs
against the 1-thread static baseline, and reports mean/min/std time, speedup,
and parallel efficiency.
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


def parse_schedule_spec(spec: str) -> tuple[str, int, str]:
    """Parse 'static', 'dynamic', or 'dynamic:1024' -> (name, chunk_size, label)."""
    if ":" in spec:
        name, chunk_str = spec.split(":", 1)
        chunk = int(chunk_str)
        if chunk < 0:
            raise ValueError(f"Chunk size must be >= 0 in '{spec}'")
    else:
        name, chunk = spec, 0

    if name not in {"static", "dynamic", "guided"}:
        raise ValueError(f"Unsupported schedule '{name}' (use static, dynamic, or guided)")

    label = f"{name}({chunk})" if chunk > 0 else name
    return name, chunk, label


def run_once(
    binary: Path,
    image: Path,
    output: Path,
    k: int,
    threads: int,
    schedule: str,
    chunk_size: int,
) -> tuple[int, float]:
    cmd = [
        str(binary),
        str(image),
        str(output),
        str(k),
        str(threads),
        schedule,
        str(chunk_size),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed (exit {result.returncode}): {' '.join(cmd)}\n"
            f"stderr: {result.stderr.strip()}"
        )
    if "nan" in result.stdout.lower() or "inf" in result.stdout.lower():
        raise RuntimeError(f"NaN/Inf detected in output:\n{result.stdout}")

    match = TIME_PATTERN.search(result.stdout)
    if not match:
        raise RuntimeError(f"Could not parse timing from output:\n{result.stdout}")

    return int(match.group(1)), float(match.group(2))


def run_stress_suite(binary: Path, out_dir: Path) -> int:
    """Run edge-case stress tests using the shared test images in data/input/."""
    cases = [
        (
            "Odd/Prime Dims",
            Path("data/input/odd_101x73.png"),
            4,
            [(1, "static", 0), (3, "static", 0), (5, "static", 0), (7, "static", 0), (5, "dynamic", 16)],
        ),
        (
            "1x1 Minimal",
            Path("data/input/tiny_1x1.png"),
            3,
            [(1, "static", 0), (4, "static", 0), (4, "dynamic", 1)],
        ),
        (
            "Empty Clusters",
            Path("data/input/solid_200x200.png"),
            5,
            [(1, "static", 0), (4, "static", 0), (7, "dynamic", 64)],
        ),
        (
            "Single Cluster",
            Path("data/input/TA_provided.jpg"),
            1,
            [(1, "static", 0), (3, "static", 0), (7, "static", 0)],
        ),
        (
            "High K (K=8)",
            Path("data/input/TA_provided.jpg"),
            8,
            [(1, "static", 0), (3, "static", 0), (5, "static", 0), (7, "dynamic", 512)],
        ),
    ]

    print(f"Running OpenMP edge-case stress suite ({len(cases)} cases)...\n")
    header = f"{'Test Case':<16} | {'Image':<28} | {'K':>2} | {'Iters':>5} | {'Configs':>7} | {'Result':>6}"
    print(header)
    print("-" * len(header))

    all_passed = True
    generated: list[Path] = []
    try:
        for name, img, k, configs in cases:
            if not img.exists():
                print(f"Error: missing test image '{img}'.", file=sys.stderr)
                return 1
            base_out: Path | None = None
            passed = True
            iters = 0
            for idx, (t, sched, chunk) in enumerate(configs):
                out_path = out_dir / f"_stress_{img.stem}_k{k}_{idx}.png"
                generated.append(out_path)
                iters, _ = run_once(binary, img, out_path, k, t, sched, chunk)
                if base_out is None:
                    base_out = out_path
                elif not filecmp.cmp(base_out, out_path, shallow=False):
                    passed = False
            all_passed = all_passed and passed
            status = "PASS" if passed else "FAIL"
            print(f"{name:<16} | {str(img):<28} | {k:>2d} | {iters:>5d} | {len(configs):>7d} | {status:>6}")
    finally:
        for f in generated:
            if f.exists():
                f.unlink()

    print()
    return 0 if all_passed else 2


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark kmeans_omp across OpenMP schedules and thread counts."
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
        "--schedules",
        type=str,
        nargs="+",
        default=["static", "dynamic", "dynamic:1024"],
        help="Schedules to compare, optionally with ':chunk_size' "
        "(default: static dynamic dynamic:1024)",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=5,
        help="Measured runs per configuration (default: 5)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Warmup runs per configuration before measuring (default: 1)",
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
    parser.add_argument(
        "--stress",
        action="store_true",
        help="Run the edge-case stress test suite (odd dims, 1x1, empty clusters, K=1, K=8) before benchmarking (or alone with --stress-only)",
    )
    parser.add_argument(
        "--stress-only",
        action="store_true",
        help="Run only the edge-case stress test suite and exit",
    )
    args = parser.parse_args()

    if not args.binary.exists():
        print(
            f"Error: binary not found at '{args.binary}'. Build first with: cmake --build build",
            file=sys.stderr,
        )
        return 1

    out_dir = Path("data/output")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.stress or args.stress_only:
        rc = run_stress_suite(args.binary, out_dir)
        if rc != 0 or args.stress_only:
            return rc

    if not args.image.exists():
        print(f"Error: input image not found at '{args.image}'.", file=sys.stderr)
        return 1
    if args.k <= 0 or args.runs <= 0 or any(t <= 0 for t in args.threads):
        print("Error: --k, --runs, and all --threads values must be positive.", file=sys.stderr)
        return 1

    try:
        parsed_schedules = [parse_schedule_spec(s) for s in dict.fromkeys(args.schedules)]
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    thread_list = list(dict.fromkeys(args.threads))
    if 1 in thread_list:
        thread_list.remove(1)
        thread_list.insert(0, 1)

    sched_labels = [lbl for _, _, lbl in parsed_schedules]
    print(f"Benchmarking {args.binary}")
    print(
        f"Image: {args.image} | K={args.k} | Threads={thread_list} | "
        f"Schedules={sched_labels} | Warmup={args.warmup} | Runs={args.runs}\n"
    )

    results = []
    baseline_output: Path | None = None
    baseline_mean_ms: float | None = None
    generated_files: list[Path] = []

    try:
        for sched_name, chunk_size, sched_label in parsed_schedules:
            safe_sched = f"{sched_name}_{chunk_size}"
            for t in thread_list:
                out_path = out_dir / f"_bench_omp_k{args.k}_{safe_sched}_t{t}.png"
                generated_files.append(out_path)

                for _ in range(args.warmup):
                    run_once(args.binary, args.image, out_path, args.k, t, sched_name, chunk_size)

                times_ms = []
                iterations = 0
                for _ in range(args.runs):
                    iterations, elapsed_ms = run_once(
                        args.binary, args.image, out_path, args.k, t, sched_name, chunk_size
                    )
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
                        "schedule": sched_label,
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

    # Print formatted comparison table
    header = (
        f"{'Schedule':<14} | {'Threads':>7} | {'Iters':>5} | {'Mean (ms)':>10} | "
        f"{'Min (ms)':>9} | {'Std (ms)':>8} | {'Speedup':>8} | {'Efficiency':>10} | {'Match':>5}"
    )
    print(header)
    print("-" * len(header))
    for i, r in enumerate(results):
        if i > 0 and results[i - 1]["schedule"] != r["schedule"]:
            print("-" * len(header))
        match_str = "OK" if r["exact_match"] else "DIFF!"
        print(
            f"{r['schedule']:<14} | {r['threads']:>7d} | {r['iterations']:>5d} | "
            f"{r['mean_ms']:>10.3f} | {r['min_ms']:>9.3f} | {r['std_ms']:>8.3f} | "
            f"{r['speedup']:>7.2f}x | {r['efficiency_pct']:>9.1f}% | {match_str:>5}"
        )

    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
        print(f"\nSaved CSV to {args.csv}")

    if any(not r["exact_match"] for r in results):
        print("\nWARNING: Output PNG mismatch detected across configurations!", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
