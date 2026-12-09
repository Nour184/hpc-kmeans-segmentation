#include <iostream>
#include <mpi.h>
#include "constants.h"
#include "io.h"

using namespace std;
int main(int argc, char* argv[]){
    MPI_Init(&argc, &argv);

    int rank = 0;
    int numProcs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &numProcs);
    
    if (argc < 4) {
        if (rank == 0) {
            cerr << "Usage: mpiexec -n <P> " << argv[0] << " <input_path> <output_path> <K>\n";
        }
        MPI_Finalize();
        return 1;
    }

    string inputPath = argv[1];
    string outputPath = argv[2];
    int k = stoi(argv[3]);

    if (k <= 0) {
        if (rank == 0) {
            cerr << "Error: K must be a positive number.\n";
        }
        MPI_Finalize();
        return 1;
    }
    return 0;
}