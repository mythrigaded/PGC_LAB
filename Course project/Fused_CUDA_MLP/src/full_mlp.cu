
#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <cuda_runtime.h>

#define B 128
#define D 256
#define H 512
#define O 256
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

// GELU approximation
__device__ float gelu(float x) {
    float inner = 0.7978845608f *
        (x + 0.044715f * x * x * x);

    return 0.5f * x * (1.0f + tanhf(inner));
}

// =====================================================
// UNFUSED IMPLEMENTATION
// =====================================================

// Kernel 1: First matrix multiplication
__global__ void matmul1(
    const float* X,
    const float* W1,
    float* Z1
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < B * H) {
        int row = idx / H;
        int col = idx % H;

        float sum = 0.0f;

        for (int k = 0; k < D; k++) {
            sum += X[row * D + k] * W1[k * H + col];
        }

        Z1[idx] = sum;
    }
}

// Kernel 2: First bias addition
__global__ void bias1(
    float* Z1,
    const float* b1
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < B * H) {
        Z1[idx] += b1[idx % H];
    }
}

// Kernel 3: GELU activation
__global__ void geluKernel(float* Z1) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < B * H) {
        Z1[idx] = gelu(Z1[idx]);
    }
}

// Kernel 4: Second matrix multiplication
__global__ void matmul2(
    const float* H1,
    const float* W2,
    float* Z2
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < B * O) {
        int row = idx / O;
        int col = idx % O;

        float sum = 0.0f;

        for (int k = 0; k < H; k++) {
            sum += H1[row * H + k] * W2[k * O + col];
        }

        Z2[idx] = sum;
    }
}

// Kernel 5: Second bias addition
__global__ void bias2(
    float* Z2,
    const float* b2
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < B * O) {
        Z2[idx] += b2[idx % O];
    }
}

// =====================================================
// FUSED IMPLEMENTATION
// =====================================================

// Fused Kernel 1:
// Matrix multiplication + Bias + GELU
__global__ void fusedLayer1(
    const float* X,
    const float* W1,
    const float* b1,
    float* H1
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < B * H) {
        int row = idx / H;
        int col = idx % H;

        float sum = 0.0f;

        for (int k = 0; k < D; k++) {
            sum += X[row * D + k] * W1[k * H + col];
        }

        sum += b1[col];

        H1[idx] = gelu(sum);
    }
}

// Fused Kernel 2:
// Matrix multiplication + Bias
__global__ void fusedLayer2(
    const float* H1,
    const float* W2,
    const float* b2,
    float* Y
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < B * O) {
        int row = idx / O;
        int col = idx % O;

        float sum = 0.0f;

        for (int k = 0; k < H; k++) {
            sum += H1[row * H + k] * W2[k * O + col];
        }

        Y[idx] = sum + b2[col];
    }
}

// =====================================================
// MAIN PROGRAM
// =====================================================

int main() {

    std::cout << "====================================\n";
    std::cout << " COMPLETE TRANSFORMER MLP\n";
    std::cout << "====================================\n";

    const int sizeX = B * D;
    const int sizeW1 = D * H;
    const int sizeW2 = H * O;
    const int sizeH = B * H;
    const int sizeY = B * O;

    // Host memory
    std::vector<float> X(sizeX);
    std::vector<float> W1(sizeW1);
    std::vector<float> W2(sizeW2);

    std::vector<float> b1(H);
    std::vector<float> b2(O);

    std::vector<float> outputUnfused(sizeY);
    std::vector<float> outputFused(sizeY);

    // Initialize input
    for (int i = 0; i < sizeX; i++)
        X[i] = 0.01f * sinf(i * 0.01f);

    for (int i = 0; i < sizeW1; i++)
        W1[i] = 0.01f * cosf(i * 0.01f);

    for (int i = 0; i < sizeW2; i++)
        W2[i] = 0.01f * sinf(i * 0.02f);

    for (int i = 0; i < H; i++)
        b1[i] = 0.001f * i;

    for (int i = 0; i < O; i++)
        b2[i] = 0.001f * i;

    // Device memory
    float *d_X, *d_W1, *d_W2;
    float *d_b1, *d_b2;
    float *d_H_unfused, *d_H_fused;
    float *d_Z_unfused, *d_Z_fused;

    CUDA_CHECK(cudaMalloc(&d_X, sizeX * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W1, sizeW1 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W2, sizeW2 * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&d_b1, H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b2, O * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&d_H_unfused, sizeH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_H_fused, sizeH * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&d_Z_unfused, sizeY * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Z_fused, sizeY * sizeof(float)));

    // Copy data to GPU
    CUDA_CHECK(cudaMemcpy(d_X, X.data(),
        sizeX * sizeof(float), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_W1, W1.data(),
        sizeW1 * sizeof(float), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_W2, W2.data(),
        sizeW2 * sizeof(float), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_b1, b1.data(),
        H * sizeof(float), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_b2, b2.data(),
        O * sizeof(float), cudaMemcpyHostToDevice));

    int blocksH = (sizeH + THREADS - 1) / THREADS;
    int blocksY = (sizeY + THREADS - 1) / THREADS;

    // CUDA events
    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // =================================================
    // WARM-UP
    // =================================================

    for (int i = 0; i < WARMUP; i++) {

        matmul1<<<blocksH, THREADS>>>(d_X, d_W1, d_H_unfused);
        bias1<<<blocksH, THREADS>>>(d_H_unfused, d_b1);
        geluKernel<<<blocksH, THREADS>>>(d_H_unfused);

        matmul2<<<blocksY, THREADS>>>(
            d_H_unfused, d_W2, d_Z_unfused
        );

        bias2<<<blocksY, THREADS>>>(d_Z_unfused, d_b2);

        fusedLayer1<<<blocksH, THREADS>>>(
            d_X, d_W1, d_b1, d_H_fused
        );

        fusedLayer2<<<blocksY, THREADS>>>(
            d_H_fused, d_W2, d_b2, d_Z_fused
        );
    }

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // =================================================
    // UNFUSED BENCHMARK
    // =================================================

    std::cout << "\nBenchmarking full unfused MLP...\n";

    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < ITERATIONS; i++) {

        matmul1<<<blocksH, THREADS>>>(d_X, d_W1, d_H_unfused);

        bias1<<<blocksH, THREADS>>>(d_H_unfused, d_b1);

        geluKernel<<<blocksH, THREADS>>>(d_H_unfused);

        matmul2<<<blocksY, THREADS>>>(
            d_H_unfused, d_W2, d_Z_unfused
        );

        bias2<<<blocksY, THREADS>>>(d_Z_unfused, d_b2);
    }

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float unfusedTotal = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(
        &unfusedTotal, start, stop
    ));

    float unfusedAverage = unfusedTotal / ITERATIONS;

    // =================================================
    // FUSED BENCHMARK
    // =================================================

    std::cout << "Benchmarking full fused MLP...\n";

    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < ITERATIONS; i++) {

        fusedLayer1<<<blocksH, THREADS>>>(
            d_X, d_W1, d_b1, d_H_fused
        );

        fusedLayer2<<<blocksY, THREADS>>>(
            d_H_fused, d_W2, d_b2, d_Z_fused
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

    // =================================================
    // CORRECTNESS TEST
    // =================================================

    CUDA_CHECK(cudaMemcpy(outputUnfused.data(), d_Z_unfused,
        sizeY * sizeof(float), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy(outputFused.data(), d_Z_fused,
        sizeY * sizeof(float), cudaMemcpyDeviceToHost));

    float maxError = 0.0f;
    int mismatchCount = 0;

    for (int i = 0; i < sizeY; i++) {

        float error = fabsf(
            outputUnfused[i] - outputFused[i]
        );

        maxError = std::max(maxError, error);

        if (error > 1e-5f)
            mismatchCount++;
    }

    // =================================================
    // PERFORMANCE RESULTS
    // =================================================

    float speedup = unfusedAverage / fusedAverage;

    float improvement =
        (unfusedAverage - fusedAverage) /
        unfusedAverage * 100.0f;

    std::cout << std::fixed << std::setprecision(6);

    std::cout << "\n====================================\n";
    std::cout << " FULL MLP RESULTS\n";
    std::cout << "====================================\n";

    std::cout << "Batch Size: " << B << "\n";
    std::cout << "Input Dimension: " << D << "\n";
    std::cout << "Hidden Dimension: " << H << "\n";
    std::cout << "Output Dimension: " << O << "\n";

    std::cout << "\nWarm-up Iterations: " << WARMUP << "\n";
    std::cout << "Measured Iterations: " << ITERATIONS << "\n";

    std::cout << "\nUnfused Kernel Launches: 5\n";
    std::cout << "Fused Kernel Launches: 2\n";

    std::cout << "\nUnfused Average Time: "
              << unfusedAverage << " ms\n";

    std::cout << "Fused Average Time: "
              << fusedAverage << " ms\n";

    std::cout << "Speedup: " << speedup << "x\n";

    std::cout << "Performance Improvement: "
              << improvement << "%\n";

    std::cout << "\nMaximum Absolute Error: "
              << maxError << "\n";

    std::cout << "Mismatched Elements: "
              << mismatchCount << "\n";

    if (mismatchCount == 0)
        std::cout << "Correctness: PASS\n";
    else
        std::cout << "Correctness: FAIL\n";

    std::cout << "\nFirst 10 Final Output Values:\n";

    for (int i = 0; i < 10; i++)
        std::cout << outputFused[i] << " ";

    std::cout << "\n\nFull Transformer MLP test completed!\n";

    // Cleanup
    CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(d_W1));
    CUDA_CHECK(cudaFree(d_W2));

    CUDA_CHECK(cudaFree(d_b1));
    CUDA_CHECK(cudaFree(d_b2));

    CUDA_CHECK(cudaFree(d_H_unfused));
    CUDA_CHECK(cudaFree(d_H_fused));

    CUDA_CHECK(cudaFree(d_Z_unfused));
    CUDA_CHECK(cudaFree(d_Z_fused));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return mismatchCount == 0 ? 0 : 1;
}
