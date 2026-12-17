#include "kmeans_mpi.h"
#include "constants.h"

#include <mpi.h>
#include <cmath>
#include <vector>

using namespace std;


// Finds the nearest centroid for one pixel
static int nearestCentroid(
    unsigned char pixel,
    const vector<double>& centroids,
    int k
) {

    double minDistance =
        abs(static_cast<double>(pixel) - centroids[0]);

    int nearestCluster = 0;

    for (int c = 1; c < k; c++) {

        double distance =
            abs(static_cast<double>(pixel) - centroids[c]);

        if (distance < minDistance) {

            minDistance = distance;
            nearestCluster = c;
        }
    }

    return nearestCluster;
}


// Runs the parallel K-means algorithm
KMeansMPIResult kmeansLoopMPI(

    const vector<unsigned char>& localPixels,

    vector<double>& centroids,

    int k,

    vector<int>& localAssignments

) {

    KMeansMPIResult result;

    result.iterations = 0;
    result.computeTime = 0.0;
    result.commTime = 0.0;


    int localN = static_cast<int>(localPixels.size());

    localAssignments.assign(localN, 0);


    // First K elements: local sums
    // Last K elements: local counts

    vector<double> partial(2 * k, 0.0);

    vector<double> total(2 * k, 0.0);


    // Main K-means iterations

    for (
        int iter = 0;
        iter < KMeansConfig::MAX_ITERATIONS;
        iter++
    ) {

        result.iterations++;


        // Step 1: Local assignment and accumulation

        double t0 = MPI_Wtime();


        for (int j = 0; j < 2 * k; j++) {

            partial[j] = 0.0;
        }


        for (int i = 0; i < localN; i++) {

            int nearestCluster =
                nearestCentroid(localPixels[i], centroids, k);

            localAssignments[i] = nearestCluster;


            // Accumulate pixel intensity
            partial[nearestCluster] += localPixels[i];


            // Accumulate pixel count
            partial[k + nearestCluster] += 1.0;
        }


        double t1 = MPI_Wtime();

        result.computeTime += t1 - t0;


        // Step 2: Combine sums and counts across all processes

        MPI_Allreduce(
            partial.data(),
            total.data(),
            2 * k,
            MPI_DOUBLE,
            MPI_SUM,
            MPI_COMM_WORLD
        );


        double t2 = MPI_Wtime();

        result.commTime += t2 - t1;


        // Step 3: Update centroids

        double maxShift = 0.0;


        for (int c = 0; c < k; c++) {

            // Keep the old centroid if the cluster is empty

            if (total[k + c] == 0) {

                continue;
            }


            double newCentroid =
                total[c] / total[k + c];


            double shift =
                abs(newCentroid - centroids[c]);


            if (shift > maxShift) {

                maxShift = shift;
            }


            centroids[c] = newCentroid;
        }


        result.computeTime += MPI_Wtime() - t2;


        // Step 4: Check convergence

        if (maxShift < KMeansConfig::CONVERGENCE_EPSILON) {

            break;
        }
    }


    // Final reassignment using the final centroids

    double f0 = MPI_Wtime();


    for (int i = 0; i < localN; i++) {

        localAssignments[i] =
            nearestCentroid(localPixels[i], centroids, k);
    }


    result.computeTime += MPI_Wtime() - f0;


    return result;
}