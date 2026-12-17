/*    This file contains the header for the OpenMP implementation of k-means clustering.
       basically functions declarations 
*/
#pragma once
#include <vector>
#include <omp.h>
#include "constants.h"
/*
 * OpenMP Assignment Step (runs once per K-Means iteration):
 * Assigns each pixel in parallel to its closest centroid and collects
 * the sums and counts needed to compute the next iteration's centroids.
 *
 * Inputs (read-only):
 *   - input_pixels         : All grayscale pixel intensities of the image (0-255).
 *   - centroids            : Current cluster center values (size = K).
 *
 * Outputs (filled by this function):
 *   - labels               : Stores the assigned cluster index (0 to K-1) for each pixel.
 *   - totalIntensity       : Sum of pixel intensities belonging to each cluster (size = K).
 *   - pixelCountPerCluster : Number of pixels assigned to each cluster (size = K).
 */
void assignPixels_omp(const std::vector<unsigned char> &input_pixels, const std::vector<double> &centroids,  
                      std::vector<int>& labels, std::vector<double>& totalIntensity, 
                      std::vector<long long>& pixelCountPerCluster);


/*
 * Centroid Update Step (runs once per K-Means iteration, after assignPixels_omp):
 * Recomputes each cluster's centroid as the mean intensity of its assigned pixels.
 * Clusters with 0 assigned pixels are left unchanged (empty-cluster safeguard).
 *
 * Inputs:
 *   - centroids            : Current cluster center values (size = K); updated in-place.
 *   - totalIntensity       : Sum of pixel intensities per cluster (size = K).
 *   - pixelCountPerCluster : Number of pixels assigned to each cluster (size = K).
 *
 * Returns:
 *   - true  if at least one centroid shifted by >= KMeansConfig::CONVERGENCE_EPSILON
 *           (keep iterating).
 *   - false if all centroids shifted by < KMeansConfig::CONVERGENCE_EPSILON
 *           (converged — stop iterating).
 */
bool updateCentroids_omp(std::vector<double>& centroids,
                         const std::vector<double>& totalIntensity,
                         const std::vector<long long>& pixelCountPerCluster);

/*
 * OpenMP Image Reconstruction Step (runs once after K-Means finishes):
 * Replaces each pixel with the rounded intensity of its assigned cluster centroid.
 *
 * Inputs (read-only):
 *   - labels        : Final cluster index (0 to K-1) for each pixel.
 *   - centroids     : Final cluster center values (size = K).
 *
 * Outputs:
 *   - output_pixels : Pre-allocated grayscale output buffer (size = labels.size()).
 */
void reconstructImage_omp(const std::vector<int>& labels,
                          const std::vector<double>& centroids,
                          unsigned char* output_pixels);