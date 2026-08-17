%%writefile cuda_device_info.cu
#include <iostream>
#include <cuda_runtime.h>

int getCoresPerSM(int major, int minor) {
    switch (major) {
        case 2: // Fermi
            return (minor == 1) ? 48 : 32;

        case 3: // Kepler
            return 192;

        case 5: // Maxwell
            return 128;

        case 6: // Pascal
            if (minor == 1 || minor == 2)
                return 128;
            if (minor == 0)
                return 64;
            return 128;

        case 7: // Volta / Turing
            return 64;

        case 8: // Ampere / Ada
            if (minor == 0)
                return 64;
            if (minor == 6 || minor == 9)
                return 128;
            return 64;

        case 9: // Hopper / Blackwell
            return 128;

        default:
            return 128;
    }
}

int main() {
    int deviceCount = 0;

    cudaError_t error = cudaGetDeviceCount(&deviceCount);

    if (error != cudaSuccess) {
        std::cerr << "CUDA Error: "
                  << cudaGetErrorString(error)
                  << std::endl;
        return 1;
    }

    std::cout << "Found "
              << deviceCount
              << " CUDA device(s).\n"
              << std::endl;

    for (int i = 0; i < deviceCount; ++i) {

        cudaDeviceProp prop;

        cudaGetDeviceProperties(&prop, i);

        std::cout << "--- Device "
                  << i << ": "
                  << prop.name
                  << " ---" << std::endl;

        std::cout << "  Compute Capability:          "
                  << prop.major << "."
                  << prop.minor << std::endl;

        std::cout << "  Total Global Memory:         "
                  << prop.totalGlobalMem / (1024 * 1024)
                  << " MB" << std::endl;

        std::cout << "  Streaming Multiprocessors:   "
                  << prop.multiProcessorCount
                  << std::endl;

        int coresPerSM =
            getCoresPerSM(prop.major, prop.minor);

        std::cout << "  Cores Per SM:                "
                  << coresPerSM
                  << std::endl;

        std::cout << "  Total Cores:                 "
                  << prop.multiProcessorCount * coresPerSM
                  << std::endl;

        std::cout << "  Max Threads Per Block:       "
                  << prop.maxThreadsPerBlock
                  << std::endl;

        std::cout << "  Shared Memory Per Block:     "
                  << prop.sharedMemPerBlock / 1024
                  << " KB" << std::endl;

        std::cout << "  Warp Size:                   "
                  << prop.warpSize
                  << std::endl;

        std::cout << "  Memory Bus Width:            "
                  << prop.memoryBusWidth
                  << " bits" << std::endl;

        std::cout << "  L2 Cache Size:               "
                  << prop.l2CacheSize / 1024
                  << " KB" << std::endl;

        std::cout << "  Max Threads Per SM:          "
                  << prop.maxThreadsPerMultiProcessor
                  << std::endl;

        std::cout << "  Concurrent Kernels:          "
                  << (prop.concurrentKernels ? "Yes" : "No")
                  << std::endl;

        std::cout << std::endl;
    }

    return 0;
}
