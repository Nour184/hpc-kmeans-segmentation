#include <iostream>
#include "io.h"
#include "kmeans_omp.h"

using namespace std;
int main(int argc, char* argv[]){

    //either get the k from here or use the default one defined in "constants.h"
    if (argc < 4) {
        cerr << "Usage: " << argv[0] << " <input_path> <output_path> <K> [num_threads]\n";
        return 1;
    }

    string inputPath = argv[1];
    string outputPath = argv[2];
    int k = stoi(argv[3]);
    int numThreads = (argc >= 5) ? stoi(argv[4]) : omp_get_max_threads();

    if (k <= 0 || numThreads <= 0) {
        cerr << "Error: K and num_threads must be positive numbers.\n";
        return 1;
    }
    // dont know what num should we assign in here : omp_set_num_threads(numThreads);
    return 0;
}