#ifndef KMEANS_MPI_H
#define KMEANS_MPI_H

#include <vector>

// Stores the results and timing information
struct KMeansMPIResult {
    int iterations;
    double computeTime;
    double commTime;
};

// Executes the parallel K-means algorithm
KMeansMPIResult kmeansLoopMPI(
    const std::vector<unsigned char>& localPixels,
    std::vector<double>& centroids,
    int k,
    std::vector<int>& localAssignments
);

#endif