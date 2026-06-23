#include <iostream>
#include <fstream>
#include <chrono>
#include <cstdio>
#include <vector>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

using namespace std;
using namespace std::chrono;

// Copy a large file and measure time
void copy_large_file(const std::string& source, const std::string& dest) {
    std::cout << "Starting large file copy..." << std::endl;
    auto start = high_resolution_clock::now();

    std::ifstream src(source, std::ios::binary);
    std::ofstream dst(dest, std::ios::binary);

    dst << src.rdbuf(); // Direct stream copy

    auto end = high_resolution_clock::now();
    duration<double> elapsed = end - start;

    std::cout << "Large file copy completed in " << elapsed.count() << " seconds.\n" << std::endl;
}

// Create, write, and read multiple small files and measure total time
void benchmark_small_file_io(const std::string& dir_path, int file_count = 50) {
    std::cout << "Starting small file read/write benchmark..." << std::endl;
    mkdir(dir_path.c_str(), 0777);  // Create directory

    std::string sample_data(512 * 1024, 'x'); // 512 KB of data
    auto start = high_resolution_clock::now();

    // Write files
    for (int i = 0; i < file_count; ++i) {
        std::string file_path = dir_path + "/file_" + std::to_string(i) + ".txt";
        std::ofstream out(file_path, std::ios::binary);
        out.write(sample_data.c_str(), sample_data.size());
    }

    // Read files
    std::string buffer;
    buffer.reserve(sample_data.size());
    for (int i = 0; i < file_count; ++i) {
        std::string file_path = dir_path + "/file_" + std::to_string(i) + ".txt";
        std::ifstream in(file_path, std::ios::binary);
        buffer.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    }

    auto end = high_resolution_clock::now();
    duration<double> elapsed = end - start;

    std::cout << "Small file I/O completed in " << elapsed.count() << " seconds.\n" << std::endl;

    // Cleanup: delete files and folder
    for (int i = 0; i < file_count; ++i) {
        std::string file_path = dir_path + "/file_" + std::to_string(i) + ".txt";
        std::remove(file_path.c_str());
    }
    rmdir(dir_path.c_str());
}

// Check if a file exists
bool file_exists(const std::string& filename) {
    std::ifstream f(filename.c_str());
    return f.good();
}

// Entry point
int main() {
    std::string large_file_src = "test_500mb.bin";
    std::string large_file_dst = "copy_500mb.bin";

    // Create the 500MB file if it doesn't exist
    if (!file_exists(large_file_src)) {
        std::cout << "Generating 500MB test file..." << std::endl;
        std::ofstream out(large_file_src, std::ios::binary);
        std::vector<char> data(1024 * 1024, 'a'); // 1MB chunk
        for (int i = 0; i < 500; ++i) {
            out.write(data.data(), data.size());
        }
        std::cout << "File generated.\n" << std::endl;
    }

    // Run the benchmarks
    copy_large_file(large_file_src, large_file_dst);
    benchmark_small_file_io("small_files");

    // Clean up large file copy
    std::remove(large_file_dst.c_str());

    return 0;
}


// Compile using
//      g++ -std=c++11 io_benchmark.cpp -o io_benchmark

// Run using
//      ./io_benchmark