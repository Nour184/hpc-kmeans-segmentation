# Parallel Grayscale Image Segmentation (1D K-Means)

HPC project implementing 1D K-Means grayscale image segmentation in **Sequential**, **OpenMP**, and **MPI** C++, supporting dynamic image dimensions and dynamic thread/process counts.

---

## Project Structure

```text
hpc-kmeans-segmentation/
├── CMakeLists.txt
├── data/
│   ├── input/                 # Shared test images
│   └── output/                # Segmented PNG outputs
├── helper_library/
│   ├── stb_image.h
│   └── stb_image_write.h
└── src/
    ├── common/
    │   ├── include/
    │   │   ├── constants.h    # Shared KMeansConfig (limits, initCentroids, rounding)
    │   │   └── io.h           # grayScaleImg class header
    │   └── io.cpp             # Grayscale loading & PNG saving
    ├── launcher/
    │   └── main_launcher.cpp  # Interactive cross-platform menu
    ├── seq/
    │   └── main_seq.cpp       # Sequential baseline
    ├── openmp/
    │   └── main_omp.cpp       # OpenMP implementation
    └── mpi/
        └── main_mpi.cpp       # MPI implementation
```

---

## Prerequisites by Operating System

### Windows
* **CMake** (3.16+) and a C++17 compiler (**MinGW-w64 + Ninja** recommended, or Visual Studio Build Tools with C++).
* **OpenMP:** Included automatically with MinGW GCC and MSVC.
* **MPI (optional for non-MPI teammates):** Install both **MS-MPI Runtime** (`msmpisetup.exe`) and **MS-MPI SDK** (`msmpisdk.msi`) from Microsoft, then restart your terminal. *(If MPI is not installed, CMake skips `kmeans_mpi` cleanly without failing the build.)*

### Linux / WSL (Ubuntu / Debian)
```bash
sudo apt update
sudo apt install build-essential cmake openmpi-bin libopenmpi-dev
```
*(OpenMP is included with `g++`.)*

### macOS
```bash
brew install cmake libomp open-mpi
```
*(Apple Clang does not ship with OpenMP by default, so Homebrew `libomp` is required.)*

---

## Building the Project

Always run build commands from the **project root folder**.

### Windows (PowerShell)
> **Note:** Windows PowerShell 5.1 does not support `&&`. Run each command on its own line.

```powershell
cmake -S . -B build
cmake --build build --config Release
```

> **Visual Studio Generator Note:** If CMake uses Visual Studio instead of Ninja/MinGW, your `.exe` files are placed in `build\Release\` instead of `build\`. Either pass `-G Ninja` when configuring, or run the binaries directly from `build\Release\`.

### Linux / WSL / macOS
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

---

## Running the Project

### Option 1: Interactive Menu (Recommended for Demo)
Run the launcher from the **project root folder** (do not `cd` into `build/`):

* **Windows (PowerShell):**
  ```powershell
  .\build\kmeans_launcher.exe
  ```
* **Linux / WSL / macOS:**
  ```bash
  ./build/kmeans_launcher
  ```

### Option 2: Direct CLI Commands (Recommended for Benchmarking)

#### Windows (PowerShell)
```powershell
# Sequential: <input> <output> <K>
.\build\kmeans_seq.exe data/input/test.jpg data/output/seq.png 3

# OpenMP: <input> <output> <K> <num_threads>
.\build\kmeans_omp.exe data/input/test.jpg data/output/omp.png 3 4

# MPI: mpiexec -n <num_processes> kmeans_mpi.exe <input> <output> <K>
mpiexec -n 4 .\build\kmeans_mpi.exe data/input/test.jpg data/output/mpi.png 3
```

#### Linux / WSL / macOS
```bash
# Sequential
./build/kmeans_seq data/input/test.jpg data/output/seq.png 3

# OpenMP
./build/kmeans_omp data/input/test.jpg data/output/omp.png 3 4

# MPI
mpiexec -n 4 ./build/kmeans_mpi data/input/test.jpg data/output/mpi.png 3
```

---

## Shared Team Rules (Must Follow for Identical Outputs & Fair Benchmarks)

All three implementations (**Sequential**, **OpenMP**, **MPI**) must follow the exact same contract so their output images match pixel-for-pixel and timing comparisons in the report are valid:

1. **Use `KMeansConfig` from `constants.h`:**
   * Starting centroids: `KMeansConfig::initCentroids(k)` (never use `rand()`).
   * Max iterations: `KMeansConfig::MAX_ITERATIONS` (`100`).
   * Convergence threshold: stop when the largest centroid shift `abs(newCentroid - oldCentroid) < KMeansConfig::CONVERGENCE_EPSILON` (`1e-4`).
   * Final pixel mapping: `KMeansConfig::centroidToPixel(centroids[c])`.
2. **Empty Cluster Safeguard:** If a cluster has `0` assigned pixels in an iteration, do **not** divide by zero—leave its centroid unchanged.
3. **Prevent Integer Overflow:** Store cluster intensity sums in `double` or `long long` (a 32-bit `int` overflows on high-resolution images).
4. **Dynamic Sizes Everywhere:** Never hardcode image width, height, thread count, or process count. MPI must handle `totalPixels % numProcs != 0` cleanly (use `MPI_Scatterv` / `MPI_Gatherv`).
5. **Fair Timing:** Measure **only** the K-Means clustering loop (and MPI communication inside it). Exclude disk I/O (`load_img` / `save_img`) from the reported execution time.
6. **Keep CLI Argument Order Unchanged:** `kmeans_launcher` depends on the exact `argv` positions already set up in `main_seq.cpp`, `main_omp.cpp`, and `main_mpi.cpp`.

---

## Git Workflow

* Do **not** push directly to `main`.
* Create your squad's branch off `main` after pulling:
  * OpenMP squad: `git checkout -b openmp`
  * MPI squad: `git checkout -b mpi`
* Never commit the `build/` folder or temporary output images (`.gitignore` already ignores `build/`).