
#pragma once

#include <vector>

// Automatically selects the best number of clusters
// using the Silhouette Score.
int chooseOptimalK(
    const std::vector<unsigned char>& pixels,
    double* bestScore = nullptr
);
