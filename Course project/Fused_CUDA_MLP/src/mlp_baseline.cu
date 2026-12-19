
#include <iostream>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>

#define B 128
#define D 256
#define H 512
#define THREADS 256

// Check CUDA errors
#define CUDA_CHECK(call)                                      \
do {                                                          \
    cudaError_t err = call;                                   \
    if (err != cudaSuccess) {                                  \
        std::cerr << "CUDA Error: "                           \
                  << cudaGetErrorString(err) << std::endl;    \
        return 1;                                             \
    }                                                         \
} while (0)

// Kernel 1: Matrix multiplication
// X[B x D] * W[D x H] = Z[B x H]

__global__ void matrixMultiply(
    const float* X,
    const float* W,
    float* Z
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    int total = B * H;

    if (idx < total) {

        int row = idx / H;
        int col = idx % H;

        float sum = 0.0f;

        for (int k = 0; k < D; k++) {
            sum += X[row * D + k] * W[k * H + col];
        }

        Z[idx] = sum;
    }
}

// Kernel 2: Separate bias addition

__global__ void biasAdd(
    float* Z,
    const float* bias
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < B * H) {
        int col = idx % H;
        Z[idx] += bias[col];
    }
}

// Kernel 3: Separate GELU activation

__global__ void geluActivation(float* Z) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < B * H) {

        float x = Z[idx];

        float coefficient = 0.7978845608f;

        float inner = coefficient *
            (x + 0.044715f * x * x * x);

        Z[idx] = 0.5f * x * (1.0f + tanhf(inner));
    }
}

int main() {

    std::cout << "====================================\n";
    std::cout << " TRANSFORMER MLP - UNFUSED BASELINE\n";
    std::cout << "====================================\n";

    const int inputSize = B * D;
    const int weightSize = D * H;
    const int outputSize = B * H;

    // Host memory
    std::vector<float> h_X(inputSize);
    std::vector<float> h_W(weightSize);
    std::vector<float> h_bias(H);
    std::vector<float> h_Z(outputSize);

    // Initialize input data
    for (int i = 0; i < inputSize; i++) {
        h_X[i] = 0.01f * sinf(i * 0.01f);
    }

    for (int i = 0; i < weightSize; i++) {
        h_W[i] = 0.01f * cosf(i * 0.01f);
    }

    for (int i = 0; i < H; i++) {
        h_bias[i] = 0.001f * i;
    }

    // Device memory
    float *d_X, *d_W, *d_bias, *d_Z;

    CUDA_CHECK(cudaMalloc(&d_X, inputSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W, weightSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bias, H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Z, outputSize * sizeof(float)));

    // Copy input data to GPU
    CUDA_CHECK(cudaMemcpy(
        d_X, h_X.data(),
        inputSize * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_W, h_W.data(),
        weightSize * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_bias, h_bias.data(),
        H * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    int blocks = (outputSize + THREADS - 1) / THREADS;

    // GPU timing
    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    // Three separate kernel launches
    matrixMultiply<<<blocks, THREADS>>>(d_X, d_W, d_Z);

    biasAdd<<<blocks, THREADS>>>(d_Z, d_bias);

    geluActivation<<<blocks, THREADS>>>(d_Z);

    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float milliseconds = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(
        &milliseconds, start, stop
    ));

    // Copy result back to CPU
    CUDA_CHECK(cudaMemcpy(
        h_Z.data(), d_Z,
        outputSize * sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    // Display sample outputs
    std::cout << "\nConfiguration:\n";
    std::cout << "Batch Size: " << B << "\n";
    std::cout << "Input Dimension: " << D << "\n";
    std::cout << "Hidden Dimension: " << H << "\n";

    std::cout << "\nKernel Launches: 3\n";

    std::cout << "Execution Time: "
              << milliseconds << " ms\n";

    std::cout << "\nFirst 10 Output Values:\n";

    for (int i = 0; i < 10; i++) {
        std::cout << h_Z[i] << " ";
    }

    std::cout << "\n\nUnfused baseline completed successfully!\n";

    // Free GPU memory
    CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(d_W));
    CUDA_CHECK(cudaFree(d_bias));
    CUDA_CHECK(cudaFree(d_Z));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return 0;
}
