#include "kmeans_omp.h"
#include <cmath>
#include <algorithm>
using namespace std;

void assignPixels_omp(const std::vector<unsigned char> &input_pixels, const std::vector<double> &centroids,  
                      std::vector<int>& labels, std::vector<double>& totalIntensity, std::vector<long long>& pixelCountPerCluster)
{
    int num_pixels = input_pixels.size();
    int k = centroids.size();

    labels.resize(num_pixels); //sizing the vector for the iteration
    totalIntensity.assign(k,0.0);
    pixelCountPerCluster.assign(k,0);

#pragma omp parallel
{

    //private data for each thread to update on their own to prevent race condiyion/overwrites
    vector<double> intensity_pThread(k,0.0);
    vector<long long> pixels_pThread(k,0);

    //schedule(runtime) allows selecting static/dynamic/guided at runtime via omp_set_schedule()
    //dont need a barrier at the end of the for loop
    #pragma omp for schedule(runtime) nowait
    for(int i = 0; i < num_pixels; i++){

        double pixel = (double)input_pixels[i];
        int chosen_cluster = 0;
        double min_intensity = fabs(pixel - centroids[0]);

        //the inner loop is already small with 3-6 clusters only so parallelizing it would cause headace only
        for(int j = 0; j < centroids.size(); j++){ 
            double distance = fabs(pixel - centroids[j]);
            if(distance < min_intensity){
                min_intensity = distance;
                chosen_cluster = j;
            }
        }
        labels[i] = chosen_cluster; //doesnt need to be critical section
        intensity_pThread[chosen_cluster] += pixel;
        pixels_pThread[chosen_cluster] += 1;
    }

    //merge all workers local values
    #pragma omp critical
    {
        for(int i = 0; i < k; i++){
            totalIntensity[i] += intensity_pThread[i];
            pixelCountPerCluster[i] += pixels_pThread[i];
        }
    }
}
}
