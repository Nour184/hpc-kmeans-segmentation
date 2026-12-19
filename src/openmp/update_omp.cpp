#include "kmeans_omp.h"
#include <cmath>

bool updateCentroids_omp(std::vector<double>& centroids,
                         const std::vector<double>& totalIntensity,
                         const std::vector<long long>& pixelCountPerCluster)
{
    int k = static_cast<int>(centroids.size());
    bool hasMoved = false;

    for (int i = 0; i < k; i++) {
        // Empty cluster safeguard: do not divide by zero, leave centroid unchanged
        if (pixelCountPerCluster[i] == 0) {
            continue;
        }

        double newCentroid = totalIntensity[i] / static_cast<double>(pixelCountPerCluster[i]);
        if (std::fabs(newCentroid - centroids[i]) >= KMeansConfig::CONVERGENCE_EPSILON) {
            hasMoved = true;
        }

        centroids[i] = newCentroid;
    }

    return hasMoved;
}

void reconstructImage_omp(const std::vector<int>& labels,
                          const std::vector<double>& centroids,
                          unsigned char* output_pixels)
{
    int k = static_cast<int>(centroids.size());
    std::vector<unsigned char> palette(k);
    for (int c = 0; c < k; c++) {
        palette[c] = KMeansConfig::centroidToPixel(centroids[c]);
    }

    int num_pixels = static_cast<int>(labels.size());

    #pragma omp parallel for schedule(runtime)
    for (int i = 0; i < num_pixels; i++) {
        output_pixels[i] = palette[labels[i]];
    }
}
