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
