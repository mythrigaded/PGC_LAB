
#include <iostream>
#include <vector>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <cuda_runtime.h>

#define B 128
#define D 256
#define H 512
#define THREADS 256

#define WARMUP 20
#define ITERATIONS 500

#define CUDA_CHECK(call)                                      \
do {                                                          \
    cudaError_t err = call;                                   \
    if (err != cudaSuccess) {                                  \
        std::cerr << "CUDA Error: "                           \
                  << cudaGetErrorString(err) << std::endl;    \
        return 1;                                             \
    }                                                         \
} while (0)

// Unfused matrix multiplication
__global__ void matrixMultiply(
    const float* X,
    const float* W,
    float* Z
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < B * H) {
        int row = idx / H;
        int col = idx % H;

        float sum = 0.0f;

        for (int k = 0; k < D; k++) {
            sum += X[row * D + k] * W[k * H + col];
        }

        Z[idx] = sum;
    }
}

// Separate bias addition
__global__ void biasAdd(
    float* Z,
    const float* bias
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < B * H) {
        Z[idx] += bias[idx % H];
    }
}

// Separate GELU
__global__ void geluActivation(float* Z) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < B * H) {

        float x = Z[idx];

        float inner = 0.7978845608f *
            (x + 0.044715f * x * x * x);

        Z[idx] = 0.5f * x * (1.0f + tanhf(inner));
    }
}

// Fused matrix multiplication + bias + GELU
__global__ void fusedMLPKernel(
    const float* X,
    const float* W,
    const float* bias,
    float* output
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < B * H) {

        int row = idx / H;
        int col = idx % H;

        float sum = 0.0f;

        for (int k = 0; k < D; k++) {
            sum += X[row * D + k] * W[k * H + col];
        }

        sum += bias[col];

        float inner = 0.7978845608f *
            (sum + 0.044715f * sum * sum * sum);

        output[idx] =
            0.5f * sum * (1.0f + tanhf(inner));
    }
}

int main() {

    std::cout << "====================================\n";
    std::cout << " TRANSFORMER MLP PERFORMANCE TEST\n";
    std::cout << "====================================\n";

    const int inputSize = B * D;
    const int weightSize = D * H;
    const int outputSize = B * H;

    std::vector<float> h_X(inputSize);
    std::vector<float> h_W(weightSize);
    std::vector<float> h_bias(H);

    // Initialize identical input data
    for (int i = 0; i < inputSize; i++)
        h_X[i] = 0.01f * sinf(i * 0.01f);

    for (int i = 0; i < weightSize; i++)
        h_W[i] = 0.01f * cosf(i * 0.01f);

    for (int i = 0; i < H; i++)
        h_bias[i] = 0.001f * i;

    // Allocate GPU memory
    float *d_X, *d_W, *d_bias;
    float *d_unfused, *d_fused;

    CUDA_CHECK(cudaMalloc(&d_X, inputSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W, weightSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bias, H * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&d_unfused, outputSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_fused, outputSize * sizeof(float)));

    // Transfer inputs to GPU
    CUDA_CHECK(cudaMemcpy(d_X, h_X.data(),
        inputSize * sizeof(float), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_W, h_W.data(),
        weightSize * sizeof(float), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(),
        H * sizeof(float), cudaMemcpyHostToDevice));

    int blocks = (outputSize + THREADS - 1) / THREADS;

    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // Warm-up both implementations
    std::cout << "\nPerforming warm-up...\n";

    for (int i = 0; i < WARMUP; i++) {

        matrixMultiply<<<blocks, THREADS>>>(d_X, d_W, d_unfused);
        biasAdd<<<blocks, THREADS>>>(d_unfused, d_bias);
        geluActivation<<<blocks, THREADS>>>(d_unfused);

        fusedMLPKernel<<<blocks, THREADS>>>(
            d_X, d_W, d_bias, d_fused
        );
    }

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Benchmark unfused implementation
    std::cout << "Benchmarking unfused implementation...\n";

    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < ITERATIONS; i++) {

        matrixMultiply<<<blocks, THREADS>>>(d_X, d_W, d_unfused);
        biasAdd<<<blocks, THREADS>>>(d_unfused, d_bias);
        geluActivation<<<blocks, THREADS>>>(d_unfused);
    }

    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float unfusedTotal = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(
        &unfusedTotal, start, stop
    ));

    float unfusedAverage = unfusedTotal / ITERATIONS;

    // Benchmark fused implementation
    std::cout << "Benchmarking fused implementation...\n";

    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < ITERATIONS; i++) {

        fusedMLPKernel<<<blocks, THREADS>>>(
            d_X, d_W, d_bias, d_fused
        );
    }

    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float fusedTotal = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(
        &fusedTotal, start, stop
    ));

    float fusedAverage = fusedTotal / ITERATIONS;

    // Calculate performance metrics
    float speedup = unfusedAverage / fusedAverage;

    float improvement =
        ((unfusedAverage - fusedAverage) / unfusedAverage) * 100.0f;

    // Display results
    std::cout << std::fixed << std::setprecision(6);

    std::cout << "\n====================================\n";
    std::cout << " BENCHMARK RESULTS\n";
    std::cout << "====================================\n";

    std::cout << "Batch Size: " << B << "\n";
    std::cout << "Input Dimension: " << D << "\n";
    std::cout << "Hidden Dimension: " << H << "\n";

    std::cout << "Warm-up Iterations: " << WARMUP << "\n";
    std::cout << "Measured Iterations: " << ITERATIONS << "\n";

    std::cout << "\nUnfused Average Time: "
              << unfusedAverage << " ms\n";

    std::cout << "Fused Average Time: "
              << fusedAverage << " ms\n";

    std::cout << "Speedup: "
              << speedup << "x\n";

    std::cout << "Performance Improvement: "
              << improvement << "%\n";

    // Save CSV results
    std::ofstream file("results/benchmark_results.csv");

    if (!file.is_open()) {
        std::cerr << "Could not create benchmark CSV file.\n";
    }
    else {
        file << "Implementation,Kernel Launches,Average Time (ms)\n";
        file << "Unfused,3," << unfusedAverage << "\n";
        file << "Fused,1," << fusedAverage << "\n";

        file.close();

        std::cout << "\nCSV results saved successfully!\n";
    }

    std::cout << "\nPerformance benchmark completed!\n";

    // Cleanup
    CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(d_W));
    CUDA_CHECK(cudaFree(d_bias));
    CUDA_CHECK(cudaFree(d_unfused));
    CUDA_CHECK(cudaFree(d_fused));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return 0;
}
