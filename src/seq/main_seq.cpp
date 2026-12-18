
#include <iostream>
#include <iomanip>
#include <string>
#include <vector>
#include <stdexcept>
#include <cmath>
#include <chrono>
#include "auto_k.h"

#include "constants.h"
#include "../common/include/io.h"

using namespace std;

int main(int argc, char* argv[]) {

    // Step 1: Validate command-line arguments
    if (argc != 4) {
        cerr << "Usage: " << argv[0]
             << " <input_path> <output_path> <K>\n";
        return 1;
    }

    // Step 2: Read arguments
    string inputPath = argv[1];
    string outputPath = argv[2];

    string kArg = argv[3];
    bool automaticK = (kArg == "auto");

    int k = 0;

    if (!automaticK) {
        try {
            size_t pos = 0;
            k = stoi(kArg, &pos);

            if (pos != kArg.size() || k <= 0) {
                throw invalid_argument("Invalid K");
            }
        }
        catch (...) {
            cerr << "Error: K must be a positive integer or 'auto'.\n";
            return 1;
        }
    }

    cout << "Input: " << inputPath << endl;
    cout << "Output: " << outputPath << endl;
    if (!automaticK) {
        cout << "K: " << k << endl;
    }

    // Step 3: Load the grayscale image
    grayScaleImg img;

    cout << "Loading image..." << endl;

    if (!img.load_img(inputPath)) {
        cerr << "Error: Could not load image.\n";
        return 1;
    }

    int n = img.total_pixels();

    if (n <= 0 || img.is_empty()) {
        cerr << "Error: Image is empty or invalid.\n";
        return 1;
    }

    cout << "Image loaded successfully!" << endl;
    cout << "Width: " << img.getWidth() << endl;
    cout << "Height: " << img.getHeight() << endl;
    cout << "Total pixels: " << n << endl;

    // Automatically determine K if requested
    if (automaticK) {
        k = chooseOptimalK(img.getPixels());
        cout << "Automatically selected K = " << k << endl;
    }

    const vector<unsigned char>& pixels = img.getPixels();

    // Step 4: Initialize centroids
    vector<double> centroids = KMeansConfig::initCentroids(k);

    // Store the cluster assigned to each pixel
    vector<int> assignments(n, 0);

    // Step 5: Start timing the K-Means computation
    auto start = chrono::steady_clock::now();

    int iterations = 0;

    // Step 6: K-Means iterations
    for (int iter = 0; iter < KMeansConfig::MAX_ITERATIONS; iter++) {

        iterations++;

        vector<double> sums(k, 0.0);
        vector<long long> counts(k, 0);

        // 6.1: Assign each pixel to its nearest centroid
        for (int i = 0; i < n; i++) {

            double minDistance = abs(
                static_cast<double>(pixels[i]) - centroids[0]
            );

            int nearestCluster = 0;

            for (int c = 1; c < k; c++) {

                double distance = abs(
                    static_cast<double>(pixels[i]) - centroids[c]
                );

                if (distance < minDistance) {
                    minDistance = distance;
                    nearestCluster = c;
                }
            }

            assignments[i] = nearestCluster;

            // Accumulate cluster sum and count
            sums[nearestCluster] += pixels[i];
            counts[nearestCluster]++;
        }

        // 6.2: Update centroids
        double maxShift = 0.0;

        for (int c = 0; c < k; c++) {

            // Empty clusters retain their previous centroid
            if (counts[c] == 0) {
                continue;
            }

            double newCentroid = sums[c] / counts[c];

            double shift = abs(newCentroid - centroids[c]);

            if (shift > maxShift) {
                maxShift = shift;
            }

            centroids[c] = newCentroid;
        }

        // 6.3: Check convergence
        if (maxShift < KMeansConfig::CONVERGENCE_EPSILON) {
            break;
        }
    }

    // Step 7: Reassign pixels using the final centroids
    // This ensures the output corresponds to the final centroid values.
    for (int i = 0; i < n; i++) {

        double minDistance = abs(
            static_cast<double>(pixels[i]) - centroids[0]
        );

        int nearestCluster = 0;

        for (int c = 1; c < k; c++) {

            double distance = abs(
                static_cast<double>(pixels[i]) - centroids[c]
            );

            if (distance < minDistance) {
                minDistance = distance;
                nearestCluster = c;
            }
        }

        assignments[i] = nearestCluster;
    }

    // Step 8: Stop timing
    auto end = chrono::steady_clock::now();

    double elapsedTime = chrono::duration<double>(end - start).count();

    // Step 9: Replace each pixel with its cluster centroid
    for (int i = 0; i < n; i++) {

        int cluster = assignments[i];

        img.data()[i] = KMeansConfig::centroidToPixel(
            centroids[cluster]
        );
    }

    // Step 10: Save the segmented image
    cout << "Saving segmented image..." << endl;

    if (!img.save_img(outputPath)) {
        cerr << "Error: Could not save output image.\n";
        return 1;
    }

    // Step 11: Display results
    cout << "\nSegmentation completed successfully!" << endl;
    cout << "Iterations: " << iterations << endl;

    cout << fixed << setprecision(6);
    cout << "Clustering time: " << elapsedTime << " seconds" << endl;

    // Machine-readable timing output for benchmarking
    cout << "TIME: " << elapsedTime << endl;

    cout << "Output saved to: " << outputPath << endl;

    return 0;
}
