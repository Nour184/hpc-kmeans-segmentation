#include <iostream>
#include <string>
#include <cstdlib> // needed for system()

using namespace std;

int main() {
    // Automatically pick the right folder slash and file extension for each OS
#ifdef _WIN32
    string prefix = "build\\";
    string ext = ".exe";
#else
    string prefix = "./build/";
    string ext = "";
#endif

    while (true) {
        int choice = 0;

        cout << "\n====================================\n";
        cout << "   K-Means Image Segmentation Menu  \n";
        cout << "====================================\n";
        cout << "1. Run Sequential\n";
        cout << "2. Run OpenMP\n";
        cout << "3. Run MPI\n";
        cout << "4. Exit\n";
        cout << "Choose an option (1-4): ";
        cin >> choice;

        if (cin.eof()) {
            break;
        }

        // Prevent infinite loop if the user types letters instead of a number
        if (cin.fail()) {
            cin.clear();
            cin.ignore(1000, '\n');
            cout << "Invalid input. Please enter a number (1-4).\n";
            continue;
        }
        cin.ignore(1000, '\n'); // clear leftover newline before getline()

        if (choice == 4) {
            cout << "Exiting...\n";
            break;
        }

        if (choice < 1 || choice > 3) {
            cout << "Invalid choice. Please enter 1, 2, 3, or 4.\n";
            continue;
        }

        string inputPath;
        string outputPath;
        int k = 3;
        int workers = 1;

        cout << "Input image path (e.g. data/input/TA_provided.jpg): ";
        getline(cin, inputPath);

        cout << "Output image path (e.g. data/output/out.png): ";
        getline(cin, outputPath);

        if (inputPath.empty() || outputPath.empty()) {
            cout << "Error: paths cannot be empty.\n";
            continue;
        }

        cout << "Number of clusters (K): ";
        cin >> k;

        if (cin.fail() || k <= 0) {
            cin.clear();
            cin.ignore(1000, '\n');
            cout << "Error: K must be a positive number.\n";
            continue;
        }

        string quotedArgs = "\"" + inputPath + "\" \"" + outputPath + "\" " + to_string(k);
        string command = "";

        if (choice == 1) {
            command = prefix + "kmeans_seq" + ext + " " + quotedArgs;
        }
        else if (choice == 2) {
            cout << "Number of threads: ";
            cin >> workers;

            if (cin.fail() || workers <= 0) {
                cin.clear();
                cin.ignore(1000, '\n');
                cout << "Error: threads must be a positive number.\n";
                continue;
            }

            int schedule_choice;
            cout << "Choose schedule type (1-> static, 2-> dynamic, 3-> guided, default: static): ";
            cin >> schedule_choice;
            if(cin.fail() || schedule_choice < 1 || schedule_choice > 3){
                cin.clear();
                cin.ignore(1000, '\n');
                cout << "Error: choose from 1 to 3 only. Will default to static.\n";
                schedule_choice = 1;
                //continue;
            }
            string scheduleName = schedule_choice == 1 ? "static" : (schedule_choice == 2 ? "dynamic" : "guided");

            int chuncksize;
            cout << "Define chunk size: (hint: no. > 0 or it will default to 0)\n";
            cin >> chuncksize;
            if(cin.fail() || chuncksize < 0){
                cin.clear();
                cin.ignore(1000, '\n');
                cout << "Error: chunk size is invalid. Will default to 0.\n";
                chuncksize = 0; //default
                //continue;
            }

            command = prefix + "kmeans_omp" + ext + " " + quotedArgs + " " + to_string(workers) + " " + scheduleName + " " + to_string(chuncksize);
        }
        else if (choice == 3) {
            cout << "Number of processes: ";
            cin >> workers;

            if (cin.fail() || workers <= 0) {
                cin.clear();
                cin.ignore(1000, '\n');
                cout << "Error: processes must be a positive number.\n";
                continue;
            }

            command = "mpiexec -n " + to_string(workers) + " " + prefix + "kmeans_mpi" + ext + " " + quotedArgs;
        }

        cout << "\nRunning: " << command << "\n\n";

        int status = system(command.c_str());

        if (status != 0) {
            cout << "\nSomething went wrong (error code: " << status << ").\n";
        } else {
            cout << "\nDone! Saved output to: " << outputPath << "\n";
        }
    }

    return 0;
}