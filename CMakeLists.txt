cmake_minimum_required(VERSION 3.16)
project(hpc_kmeans_segmentation LANGUAGES CXX)

# Use standard C++17 across GCC, Clang, and MSVC
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Default to Release (-O2/-O3) on single-config generators so benchmarks are optimized
if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Place all built executables directly in build/ across Ninja, MinGW, MSVC, Linux, and macOS
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
foreach(OUTPUTCONFIG IN ITEMS DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    string(TOUPPER "${OUTPUTCONFIG}" OUTPUTCONFIG_UPPER)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${OUTPUTCONFIG_UPPER} "${CMAKE_BINARY_DIR}")
endforeach()

# Shared I/O library (compiles stb_image once, shared by all 3 executables)
add_library(common_io STATIC
    src/common/io.cpp
    src/common/auto_k.cpp

)

target_include_directories(common_io
    PUBLIC
        "${CMAKE_SOURCE_DIR}/src/common/include"
)

target_include_directories(common_io
    SYSTEM PUBLIC
        "${CMAKE_SOURCE_DIR}/helper_library"
)

# Prevent MSVC from failing on fopen/sprintf inside stb_image_write.h
if(MSVC)
    target_compile_definitions(common_io PUBLIC _CRT_SECURE_NO_WARNINGS)
endif()

# 1. Sequential executable
add_executable(kmeans_seq
    src/seq/main_seq.cpp
)
target_link_libraries(kmeans_seq PRIVATE common_io)

# 2. OpenMP executable
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    add_executable(kmeans_omp
        src/openmp/main_omp.cpp
        src/openmp/assign_omp.cpp
        src/openmp/update_omp.cpp
        src/openmp/kmeans_omp.h
    )
    target_include_directories(kmeans_omp PRIVATE "${CMAKE_SOURCE_DIR}/src/openmp")
    target_link_libraries(kmeans_omp PRIVATE common_io OpenMP::OpenMP_CXX)
else()
    message(WARNING "OpenMP not found: skipping kmeans_omp target.")
endif()

# 3. MPI executable
find_package(MPI)
if(MPI_CXX_FOUND)
    add_executable(kmeans_mpi
        src/mpi/main_mpi.cpp
        src/mpi/kmeans.cpp
    )
    target_link_libraries(kmeans_mpi PRIVATE common_io MPI::MPI_CXX)
else()
    message(WARNING "MPI not found: skipping kmeans_mpi target. Install MS-MPI (Windows) or OpenMPI (Linux/WSL) to build it.")
endif()

# 4. Interactive Launcher
add_executable(kmeans_launcher
    src/launcher/main_launcher.cpp
)