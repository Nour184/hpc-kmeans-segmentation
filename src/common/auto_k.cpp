
#include "auto_k.h"
#include "constants.h"

#include <array>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

using namespace std;

// Assign an intensity to its nearest centroid.
static int nearestCluster(
    int intensity,
    const vector<double>& centroids
) {
    int nearest = 0;

    double minDistance = abs(intensity - centroids[0]);

    for (int c = 1; c < (int)centroids.size(); c++) {
        double distance = abs(intensity - centroids[c]);

        if (distance < minDistance) {
            minDistance = distance;
            nearest = c;
        }
    }

    return nearest;
}

// Calculate the average Silhouette Score.
// Each intensity represents all pixels having that intensity.
static double calculateSilhouette(
    const array<long long, 256>& histogram,
    const array<int, 256>& assignments,
    int k
) {
    vector<long long> clusterCounts(k, 0);

    // Count pixels in each cluster.
    for (int v = 0; v < 256; v++) {
        if (histogram[v] > 0) {
            clusterCounts[assignments[v]] += histogram[v];
        }
    }

    // Reject candidates containing empty clusters.
    for (int c = 0; c < k; c++) {
        if (clusterCounts[c] == 0) {
            return -1.0;
        }
    }

    double totalScore = 0.0;
    long long totalPixels = 0;

    for (int v = 0; v < 256; v++) {

        long long frequency = histogram[v];

        if (frequency == 0) {
            continue;
        }

        int ownCluster = assignments[v];

        double a = 0.0;
        double b = numeric_limits<double>::max();

        // Average distance to other pixels in the same cluster.
        if (clusterCounts[ownCluster] > 1) {

            double sum = 0.0;

            for (int u = 0; u < 256; u++) {
                if (histogram[u] > 0 &&
                    assignments[u] == ownCluster) {

                    sum += histogram[u] * abs(v - u);
                }
            }

            // Exclude the pixel itself.
            a = (sum - (double)frequency * 0.0) /
                (clusterCounts[ownCluster] - 1);

        }

        // Find the closest alternative cluster.
        for (int c = 0; c < k; c++) {

            if (c == ownCluster) {
                continue;
            }

            double sum = 0.0;

            for (int u = 0; u < 256; u++) {
                if (histogram[u] > 0 &&
                    assignments[u] == c) {

                    sum += histogram[u] * abs(v - u);
                }
            }

            double average = sum / clusterCounts[c];

            if (average < b) {
                b = average;
            }
        }

        double silhouette = 0.0;

        double denominator = max(a, b);

        if (denominator > 0.0) {
            silhouette = (b - a) / denominator;
        }

        totalScore += silhouette * frequency;
        totalPixels += frequency;
    }

    if (totalPixels == 0) {
        return -1.0;
    }

    return totalScore / totalPixels;
}

int chooseOptimalK(
    const vector<unsigned char>& pixels,
    double* bestScore
) {
    if (bestScore != nullptr) {
        *bestScore = 0.0;
    }

    if (pixels.empty()) {
        return 1;
    }

    // Build the grayscale intensity histogram.
    array<long long, 256> histogram{};

    int distinctIntensities = 0;

    for (unsigned char pixel : pixels) {

        if (histogram[pixel] == 0) {
            distinctIntensities++;
        }

        histogram[pixel]++;
    }

    // A uniform image needs only one cluster.
    if (distinctIntensities == 1) {
        return 1;
    }

    const int MAX_CANDIDATE_K = 10;

    int maxK = min(MAX_CANDIDATE_K, distinctIntensities);

    int bestK = 1;
    double highestScore = -numeric_limits<double>::max();

    // Evaluate candidate K values.
    for (int k = 2; k <= maxK; k++) {

        vector<double> centroids =
            KMeansConfig::initCentroids(k);

        array<int, 256> assignments{};

        vector<double> sums(k, 0.0);
        vector<long long> counts(k, 0);

        // Run K-Means using histogram frequencies.
        for (int iter = 0;
             iter < KMeansConfig::MAX_ITERATIONS;
             iter++) {

            fill(sums.begin(), sums.end(), 0.0);
            fill(counts.begin(), counts.end(), 0);

            for (int v = 0; v < 256; v++) {

                if (histogram[v] == 0) {
                    continue;
                }

                int c = nearestCluster(v, centroids);

                assignments[v] = c;

                sums[c] += (double)v * histogram[v];
                counts[c] += histogram[v];
            }

            double maxShift = 0.0;

            for (int c = 0; c < k; c++) {

                if (counts[c] == 0) {
                    continue;
                }

                double newCentroid = sums[c] / counts[c];

                double shift = abs(newCentroid - centroids[c]);

                maxShift = max(maxShift, shift);

                centroids[c] = newCentroid;
            }

            if (maxShift < KMeansConfig::CONVERGENCE_EPSILON) {
                break;
            }
        }

        // Reassign intensities using final centroids.
        fill(counts.begin(), counts.end(), 0);

        for (int v = 0; v < 256; v++) {

            if (histogram[v] == 0) {
                continue;
            }

            assignments[v] = nearestCluster(v, centroids);

            counts[assignments[v]] += histogram[v];
        }

        // Reject candidates with empty clusters.
        bool hasEmptyCluster = false;

        for (int c = 0; c < k; c++) {
            if (counts[c] == 0) {
                hasEmptyCluster = true;
                break;
            }
        }

        if (hasEmptyCluster) {
            continue;
        }

        double score = calculateSilhouette(
            histogram,
            assignments,
            k
        );

        // Strict comparison means ties favor smaller K.
        if (score > highestScore) {
            highestScore = score;
            bestK = k;
        }
    }

    if (bestScore != nullptr && bestK > 1) {
        *bestScore = highestScore;
    }

    return bestK;
}
