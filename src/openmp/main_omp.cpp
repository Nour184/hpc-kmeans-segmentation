#include <iostream>
#include "constants.h"
#include "io.h"

using namespace std;
int main(){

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
    return 0;
}