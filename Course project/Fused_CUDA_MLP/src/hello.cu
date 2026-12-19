
#include <iostream>
#include <cuda_runtime.h>

int main() {

    int deviceCount = 0;

    cudaError_t error = cudaGetDeviceCount(&deviceCount);

    if (error != cudaSuccess) {
        std::cout << "CUDA Error: "
                  << cudaGetErrorString(error)
                  << std::endl;
        return 1;
    }

    std::cout << "CUDA Initialized Successfully!" << std::endl;
    std::cout << "Number of GPUs: "
              << deviceCount << std::endl;

    for (int i = 0; i < deviceCount; i++) {

        cudaDeviceProp prop;

        cudaGetDeviceProperties(&prop, i);

        std::cout << "GPU Name: "
                  << prop.name << std::endl;

        std::cout << "Compute Capability: "
                  << prop.major << "."
                  << prop.minor << std::endl;

        std::cout << "Total GPU Memory: "
                  << prop.totalGlobalMem / (1024 * 1024)
                  << " MB" << std::endl;
    }

    return 0;
}
