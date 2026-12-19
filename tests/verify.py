
import argparse
import shutil
import subprocess
from pathlib import Path

from PIL import Image


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "tests" / "outputs"

# Support both single-config and Visual Studio CMake build locations
BUILD_DIRS = [
    PROJECT_ROOT / "build",
    PROJECT_ROOT / "build" / "Release",
]

# Microsoft MPI fallback path
MPIEXEC_FALLBACK = Path(
    r"C:\Program Files\Microsoft MPI\Bin\mpiexec.exe"
)


def find_executable(name):
    """Find a compiled executable in the build directory."""

    for directory in BUILD_DIRS:
        for candidate in (f"{name}.exe", name):
            executable = directory / candidate

            if executable.is_file():
                return executable

    raise FileNotFoundError(
        f"Could not find {name}. Build the project first."
    )


def find_mpiexec():
    """Find the MPI launcher."""

    path = shutil.which("mpiexec")

    if path:
        return path

    if MPIEXEC_FALLBACK.exists():
        return str(MPIEXEC_FALLBACK)

    raise FileNotFoundError(
        "Could not find mpiexec. Check your Microsoft MPI installation."
    )


def run_program(command, description):
    """Run a program and report whether it succeeded."""

    print(f"\nRunning: {description}")
    print("-" * 50)

    result = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=600
    )

    if result.stdout:
        print(result.stdout)

    if result.stderr:
        print(result.stderr)

    if result.returncode != 0:
        print(f"FAILED: Process returned {result.returncode}")
        return False

    print("Process completed successfully.")
    return True


def compare_images(reference_path, actual_path):
    """Compare two grayscale images pixel by pixel."""

    if not reference_path.exists():
        print(f"Missing reference image: {reference_path}")
        return False

    if not actual_path.exists():
        print(f"Missing output image: {actual_path}")
        return False

    with Image.open(reference_path) as ref:
        reference = ref.convert("L")

    with Image.open(actual_path) as actual:
        actual = actual.convert("L")

    if reference.size != actual.size:
        print("FAIL: Image dimensions do not match.")
        print(f"Reference dimensions: {reference.size}")
        print(f"Actual dimensions: {actual.size}")
        return False

    ref_pixels = reference.tobytes()
    actual_pixels = actual.tobytes()

    mismatches = 0
    first_mismatch = None

    for index, (ref_pixel, actual_pixel) in enumerate(
        zip(ref_pixels, actual_pixels)
    ):
        if ref_pixel != actual_pixel:
            mismatches += 1

            if first_mismatch is None:
                width = reference.width
                x = index % width
                y = index // width

                first_mismatch = (
                    x, y, ref_pixel, actual_pixel
                )

    total_pixels = len(ref_pixels)

    print(f"Total pixels: {total_pixels}")
    print(f"Mismatched pixels: {mismatches}")

    if first_mismatch:
        x, y, ref_value, actual_value = first_mismatch

        print(
            f"First mismatch at ({x}, {y}): "
            f"Sequential={ref_value}, MPI={actual_value}"
        )

    if mismatches == 0:
        print("PASS: Images are pixel-by-pixel identical!")
        return True

    print("FAIL: Images are different.")
    return False


def main():

    parser = argparse.ArgumentParser(
        description="Verify MPI K-Means output against sequential output."
    )

    parser.add_argument(
        "--input",
        default="data/input/TA_provided.jpg",
        help="Input image path relative to the project root."
    )

    parser.add_argument(
        "--k",
        type=int,
        default=3,
        help="Number of clusters."
    )

    parser.add_argument(
        "--processes",
        type=int,
        nargs="+",
        default=[1, 2, 4],
        help="MPI process counts to test."
    )

    args = parser.parse_args()

    if args.k <= 0:
        parser.error("K must be positive.")

    if any(p <= 0 for p in args.processes):
        parser.error("Process counts must be positive.")

    input_path = PROJECT_ROOT / args.input

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input image not found: {input_path}"
        )

    seq_exe = find_executable("kmeans_seq")
    mpi_exe = find_executable("kmeans_mpi")
    mpiexec = find_mpiexec()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Run sequential implementation once
    seq_output = OUTPUT_DIR / "sequential_reference.png"

    seq_command = [
        str(seq_exe),
        str(input_path),
        str(seq_output),
        str(args.k)
    ]

    if not run_program(seq_command, "Sequential implementation"):
        print("\nCannot continue without a valid sequential reference.")
        return

    if not seq_output.exists():
        print("\nSequential output image was not created.")
        return

    print("\nSequential reference image ready.")

    # Test MPI with each requested process count
    results = []

    for p in args.processes:

        mpi_output = OUTPUT_DIR / f"mpi_{p}_processes.png"

        mpi_command = [
            mpiexec,
            "-n",
            str(p),
            str(mpi_exe),
            str(input_path),
            str(mpi_output),
            str(args.k)
        ]

        successful_run = run_program(
            mpi_command,
            f"MPI implementation with {p} process(es)"
        )

        if successful_run:
            passed = compare_images(seq_output, mpi_output)
        else:
            passed = False

        results.append((p, passed))

    # Final summary
    print("\n" + "=" * 50)
    print("VERIFICATION SUMMARY")
    print("=" * 50)

    for p, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"{p} process(es): {status}")

    passed_count = sum(passed for _, passed in results)

    print("-" * 50)
    print(f"Passed: {passed_count}/{len(results)}")

    if passed_count == len(results):
        print("ALL TESTS PASSED!")
    else:
        print("Some tests failed. Check the output above.")


if __name__ == "__main__":
    main()
