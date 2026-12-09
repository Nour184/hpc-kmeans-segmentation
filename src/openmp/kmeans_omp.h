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


//TODO: functions for update centroids & reconstruction of the image...ex:
void updateCentroids_omp(/*add ur stuff*/);