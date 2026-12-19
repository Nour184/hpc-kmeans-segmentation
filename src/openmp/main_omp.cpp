#include <iostream>
#include <iomanip>
#include <string>
#include <vector>
#include "io.h"
#include "kmeans_omp.h"

using namespace std;

static bool configureSchedule(const string& scheduleName, int chunkSize) {
    omp_sched_t kind;
    if (scheduleName == "static") {
        kind = omp_sched_static;
    } else if (scheduleName == "dynamic") {
        kind = omp_sched_dynamic;
    } else if (scheduleName == "guided") {
        kind = omp_sched_guided;
    } else {
        cerr << "Error: schedule must be 'static', 'dynamic', or 'guided' (got '"
             << scheduleName << "').\n";
        return false;
    }

    omp_set_schedule(kind, chunkSize);
    return true;
}

int main(int argc, char* argv[]) {
    if (argc < 4) {
        cerr << "Usage: " << argv[0]
             << " <input_path> <output_path> <K> [num_threads] [schedule] [chunk_size]\n";
        cerr << "  schedule: static (default) | dynamic | guided\n";
        cerr << "  chunk_size: 0 (OpenMP default) or positive integer\n";
        return 1;
    }

    string inputPath = argv[1];
    string outputPath = argv[2];
    int k = stoi(argv[3]);
    int numThreads = (argc >= 5) ? stoi(argv[4]) : omp_get_max_threads();
    string scheduleName = (argc >= 6) ? argv[5] : "static";
    int chunkSize = (argc >= 7) ? stoi(argv[6]) : 0;

    if (k <= 0 || numThreads <= 0 || chunkSize < 0) {
        cerr << "Error: K and num_threads must be positive, and chunk_size must be >= 0.\n";
        return 1;
    }

    if (!configureSchedule(scheduleName, chunkSize)) {
        return 1;
    }

    omp_set_num_threads(numThreads);

    grayScaleImg inputImg;
    if (!inputImg.load_img(inputPath) || inputImg.is_empty()) {
        return 1;
    }

    const vector<unsigned char>& pixels = inputImg.getPixels();
    vector<double> centroids = KMeansConfig::initCentroids(k);
    vector<int> labels(pixels.size());
    vector<double> totalIntensity(k, 0.0);
    vector<long long> pixelCountPerCluster(k, 0);

    grayScaleImg outputImg(inputImg.getWidth(), inputImg.getHeight());

    // Measure only the K-Means clustering + reconstruction (exclude disk I/O)
    double startTime = omp_get_wtime();

    int iterations = 0;
    for (int iter = 0; iter < KMeansConfig::MAX_ITERATIONS; iter++) {
        iterations = iter + 1;
        assignPixels_omp(pixels, centroids, labels, totalIntensity, pixelCountPerCluster);
        bool hasMoved = updateCentroids_omp(centroids, totalIntensity, pixelCountPerCluster);
        if (!hasMoved) {
            break;
        }
    }

    reconstructImage_omp(labels, centroids, outputImg.data());

    double endTime = omp_get_wtime();
    double elapsedMs = (endTime - startTime) * 1000.0;

    if (!outputImg.save_img(outputPath)) {
        return 1;
    }

    string schedLabel = (chunkSize > 0)
        ? (scheduleName + "(" + to_string(chunkSize) + ")")
        : scheduleName;

    cout << "[OpenMP] Image: " << inputImg.getWidth() << "x" << inputImg.getHeight()
         << " (" << inputImg.total_pixels() << " pixels)\n";
    cout << "[OpenMP] K=" << k
         << " | Threads=" << numThreads
         << " | Schedule=" << schedLabel
         << " | Iterations=" << iterations
         << " | Time=" << fixed << setprecision(3) << elapsedMs << " ms\n";
    cout << "[OpenMP] Final centroids:";
    for (int c = 0; c < k; c++) {
        cout << " " << fixed << setprecision(2) << centroids[c];
    }
    cout << "\n";

    return 0;
}
