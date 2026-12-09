/* 
  feel free to change these values...they ain't my choice :)
 */
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstddef>

class KMeansConfig {
public:
    static constexpr int MIN_INTENSITY = 0;
    static constexpr int MAX_INTENSITY = 255;

    static constexpr int DEFAULT_K = 3;
    static constexpr int MAX_ITERATIONS = 100;
    static constexpr double CONVERGENCE_EPSILON = 1e-4;

    static std::vector<double> initCentroids(int k) {
        std::vector<double> centroids;
        if (k <= 0) return centroids;

        centroids.resize((size_t)k);
        const double step = (double)MAX_INTENSITY / k;
        for (int i = 0; i < k; ++i) {
            centroids[i] = (i + 0.5) * step;
        }
        return centroids;
    }

    static unsigned char centroidToPixel(double value) {
        if (value < MIN_INTENSITY) value = MIN_INTENSITY;
        if (value > MAX_INTENSITY) value = MAX_INTENSITY;
        return (unsigned char)(std::round(value));
    }
};

