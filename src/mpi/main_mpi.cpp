#include <iostream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>
#include <stdexcept>
#include <mpi.h>
#include "constants.h"
#include "io.h"
#include "kmeans_mpi.h"
#include "auto_k.h"
using namespace std;

int main(int argc, char* argv[]) {

    // Step 1: Initialize MPI
    MPI_Init(&argc, &argv);

    int rank = 0;
    int numProcs = 1;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &numProcs);

    // Step 2: Validate command-line arguments
    if (argc != 4) {

        if (rank == 0) {
            cerr << "Usage: mpiexec -n <P> "
                 << argv[0]
                 << " <input_path> <output_path> <K>\n";
        }

        MPI_Finalize();
        return 1;
    }

    // Step 3: Read arguments
    string inputPath = argv[1];
    string outputPath = argv[2];

    string kArg = argv[3];
    bool automaticK = (kArg == "auto");

    int k = 0;

    if (!automaticK) {
        try {
            size_t pos = 0;
            k = stoi(kArg, &pos);

            if (pos != kArg.size() || k <= 0) {
                throw invalid_argument("Invalid K");
            }
        }
        catch (...) {

            if (rank == 0) {
                cerr << "Error: K must be a positive integer or 'auto'.\n";
            }

            MPI_Finalize();
            return 1;
        }
    }

    if (rank == 0) {
        cout << "Input: " << inputPath << endl;
        cout << "Output: " << outputPath << endl;
        cout << "Processes: " << numProcs << endl;
    }

    // Step 4: Load image on Rank 0 only
    grayScaleImg img;

    int width = 0;
    int height = 0;
    int load_ok = 1;

    if (rank == 0) {

        cout << "Loading image..." << endl;

        if (!img.load_img(inputPath) || img.is_empty()) {

            cerr << "Error: Could not load image: "
                 << inputPath << endl;

            load_ok = 0;
        }
        else {

            width = img.getWidth();
            height = img.getHeight();

            cout << "Image loaded successfully!" << endl;
            cout << "Width: " << width << endl;
            cout << "Height: " << height << endl;
            cout << "Total pixels: "
                 << static_cast<long long>(width) * height << endl;
        }
    }

    // Step 5: Broadcast image loading status
    MPI_Bcast(
        &load_ok,
        1,
        MPI_INT,
        0,
        MPI_COMM_WORLD
    );

    // If image loading failed, all processes exit
    if (!load_ok) {

        MPI_Finalize();
        return 1;
    }

    // Step 6: Broadcast image dimensions
    MPI_Bcast(&width, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&height, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // Every process can now calculate the total pixels
    int n = width * height;

    // Step 7: Automatically select K on Rank 0 if requested
    if (rank == 0 && automaticK) {
        k = chooseOptimalK(img.getPixels());
        cout << "Automatically selected K = " << k << endl;
    }

    // Broadcast the selected K to every process
    MPI_Bcast(&k, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        cout << "K: " << k << endl;
        cout << "Processes: " << numProcs << endl;
    }

    // Step 8: Initialize centroids on Rank 0,
    // and prepare receiving storage on all other ranks
    vector<double> centroids;

    if (rank == 0) {
        centroids = KMeansConfig::initCentroids(k);
    }
    else {
        centroids.resize(k);
    }

    // Step 9: Broadcast centroids to all processes
    MPI_Bcast(
        centroids.data(),
        k,
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD
    );

    // Step 10: Calculate pixel distribution
    vector<int> counts(numProcs);
    vector<int> displs(numProcs);

    int base = n / numProcs;
    int remainder = n % numProcs;

    int offset = 0;

    for (int r = 0; r < numProcs; r++) {

        // How many pixels this rank receives
        counts[r] = base + (r < remainder ? 1 : 0);

        // Where this rank's pixels start in the original array
        displs[r] = offset;

        // Move to the next starting position
        offset += counts[r];
    }

    // Step 11: Allocate local pixel buffer
    vector<unsigned char> local(counts[rank]);

    // Step 12: Distribute pixels from Rank 0 to all processes
    MPI_Scatterv(
        rank == 0 ? img.data() : nullptr,
        counts.data(),
        displs.data(),
        MPI_UNSIGNED_CHAR,
        local.data(),
        counts[rank],
        MPI_UNSIGNED_CHAR,
        0,
        MPI_COMM_WORLD
    );

    // Step 13: Execute the parallel K-means algorithm

    vector<int> localAssignments;

    MPI_Barrier(MPI_COMM_WORLD);

    double startTime = MPI_Wtime();

    KMeansMPIResult res = kmeansLoopMPI(
        local,
        centroids,
        k,
        localAssignments
    );

    double localElapsed = MPI_Wtime() - startTime;

    double parallelElapsed = 0.0;

    MPI_Reduce(
        &localElapsed,
        &parallelElapsed,
        1,
        MPI_DOUBLE,
        MPI_MAX,
        0,
        MPI_COMM_WORLD
    );

    // Step 14: Display timing information

    if (rank == 0) {

        cout << "Iterations: " << res.iterations << endl;

        cout << fixed << setprecision(6);

        cout << "Compute time: "
            << res.computeTime << " seconds" << endl;

        cout << "Communication time: "
            << res.commTime << " seconds" << endl;

        cout << "TIME: " << parallelElapsed << endl;
    }


    // Step 15: Convert local cluster assignments into pixel intensities

    vector<unsigned char> localSegmented(localAssignments.size());

    for (size_t i = 0; i < localAssignments.size(); i++) {

        int cluster = localAssignments[i];

        localSegmented[i] = KMeansConfig::centroidToPixel(
            centroids[cluster]
        );
    }


    // Step 16: Gather segmented pixels from all processes

    MPI_Gatherv(
        localSegmented.data(),
        counts[rank],
        MPI_UNSIGNED_CHAR,

        rank == 0 ? img.data() : nullptr,

        counts.data(),
        displs.data(),

        MPI_UNSIGNED_CHAR,
        0,
        MPI_COMM_WORLD
    );


    // Step 17: Save the reconstructed image (Rank 0 only)

    int save_ok = 1;

    if (rank == 0) {

        cout << "Saving segmented image..." << endl;

        if (!img.save_img(outputPath)) {

            cerr << "Error: Could not save output image." << endl;

            save_ok = 0;
        }
        else {

            cout << "\nSegmentation completed successfully!" << endl;

            cout << "Output saved to: " << outputPath << endl;
        }
    }


    // Step 18: Broadcast saving status

    MPI_Bcast(
        &save_ok,
        1,
        MPI_INT,
        0,
        MPI_COMM_WORLD
    );


    // Finish MPI

    MPI_Finalize();

    return save_ok ? 0 : 1;
}