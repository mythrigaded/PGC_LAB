
#include <iostream>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>

#define B 128
#define D 256
#define H 512
#define THREADS 256

// CUDA error checking
#define CUDA_CHECK(call)                                      \
do {                                                          \
    cudaError_t err = call;                                   \
    if (err != cudaSuccess) {                                  \
        std::cerr << "CUDA Error: "                           \
                  << cudaGetErrorString(err) << std::endl;    \
        return 1;                                             \
    }                                                         \
} while (0)

// Fused Kernel:
// Matrix Multiplication + Bias Addition + GELU

__global__ void fusedMLPKernel(
    const float* X,
    const float* W,
    const float* bias,
    float* output
) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    int total = B * H;

    if (idx < total) {

        int row = idx / H;
        int col = idx % H;

        float sum = 0.0f;

        // Matrix multiplication
        for (int k = 0; k < D; k++) {
            sum += X[row * D + k] * W[k * H + col];
        }

        // Bias addition
        sum += bias[col];

        // GELU activation
        float coefficient = 0.7978845608f;

        float inner = coefficient *
            (sum + 0.044715f * sum * sum * sum);

        output[idx] =
            0.5f * sum * (1.0f + tanhf(inner));
    }
}

int main() {

    std::cout << "====================================\n";
    std::cout << " TRANSFORMER MLP - FUSED CUDA KERNEL\n";
    std::cout << "====================================\n";

    const int inputSize = B * D;
    const int weightSize = D * H;
    const int outputSize = B * H;

    // Host memory
    std::vector<float> h_X(inputSize);
    std::vector<float> h_W(weightSize);
    std::vector<float> h_bias(H);
    std::vector<float> h_output(outputSize);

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

    // Allocate GPU memory
    float *d_X, *d_W, *d_bias, *d_output;

    CUDA_CHECK(cudaMalloc(&d_X, inputSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W, weightSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bias, H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, outputSize * sizeof(float)));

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

    // Create CUDA events
    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Start timing
    CUDA_CHECK(cudaEventRecord(start));

    // Single fused kernel launch
    fusedMLPKernel<<<blocks, THREADS>>>(
        d_X, d_W, d_bias, d_output
    );

    CUDA_CHECK(cudaGetLastError());

    // Stop timing
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float milliseconds = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(
        &milliseconds, start, stop
    ));

    // Copy output to CPU
    CUDA_CHECK(cudaMemcpy(
        h_output.data(), d_output,
        outputSize * sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    // Display configuration
    std::cout << "\nConfiguration:\n";
    std::cout << "Batch Size: " << B << "\n";
    std::cout << "Input Dimension: " << D << "\n";
    std::cout << "Hidden Dimension: " << H << "\n";

    std::cout << "\nKernel Launches: 1\n";

    std::cout << "Execution Time: "
              << milliseconds << " ms\n";

    std::cout << "\nFirst 10 Output Values:\n";

    for (int i = 0; i < 10; i++) {
        std::cout << h_output[i] << " ";
    }

    std::cout << "\n\nFused CUDA kernel completed successfully!\n";

    // Release GPU memory
    CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(d_W));
    CUDA_CHECK(cudaFree(d_bias));
    CUDA_CHECK(cudaFree(d_output));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return 0;
}
