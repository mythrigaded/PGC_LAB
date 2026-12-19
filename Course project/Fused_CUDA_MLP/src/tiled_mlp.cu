
#include <iostream>
#include <vector>
#include <cmath>
#include <iomanip>
#include <algorithm>
#include <cuda_runtime.h>
#include <fstream>
#ifndef B
#define B 128
#endif

#ifndef D
#define D 256
#endif

#ifndef H
#define H 512
#endif

#ifndef O
#define O 256
#endif

#ifndef TILE
#define TILE 32
#endif

#define THREADS 256

#define WARMUP 20
#define ITERATIONS 100

#define CUDA_CHECK(call)                                      \
do {                                                          \
    cudaError_t err = call;                                   \
    if (err != cudaSuccess) {                                  \
        std::cerr << "CUDA Error: "                           \
                  << cudaGetErrorString(err) << std::endl;    \
        return 1;                                             \
    }                                                         \
} while (0)

__device__ float gelu(float x) {
    float inner = 0.7978845608f *
        (x + 0.044715f * x * x * x);

    return 0.5f * x * (1.0f + tanhf(inner));
}

// =====================================================
// FUSED BASELINE: FIRST MLP LAYER
// =====================================================

__global__ void baselineLayer1(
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

        H1[idx] = gelu(sum + b1[col]);
    }
}

// =====================================================
// FUSED BASELINE: SECOND MLP LAYER
// =====================================================

__global__ void baselineLayer2(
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
// TILED FUSED: FIRST MLP LAYER
// =====================================================

__global__ void tiledLayer1(
    const float* X,
    const float* W1,
    const float* b1,
    float* H1
) {
    __shared__ float tileX[TILE][TILE];
    __shared__ float tileW[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;

    float sum = 0.0f;

    for (int t = 0; t < (D + TILE - 1) / TILE; t++) {

        int xCol = t * TILE + threadIdx.x;
        int wRow = t * TILE + threadIdx.y;

        // Load input tile
        if (row < B && xCol < D) {
            tileX[threadIdx.y][threadIdx.x] =
                X[row * D + xCol];
        }
        else {
            tileX[threadIdx.y][threadIdx.x] = 0.0f;
        }

        // Load weight tile
        if (wRow < D && col < H) {
            tileW[threadIdx.y][threadIdx.x] =
                W1[wRow * H + col];
        }
        else {
            tileW[threadIdx.y][threadIdx.x] = 0.0f;
        }

        __syncthreads();

        // Multiply and accumulate
        for (int k = 0; k < TILE; k++) {
            sum += tileX[threadIdx.y][k] *
                   tileW[k][threadIdx.x];
        }

        __syncthreads();
    }

    // Fused bias + GELU
    if (row < B && col < H) {
        int idx = row * H + col;
        H1[idx] = gelu(sum + b1[col]);
    }
}

// =====================================================
// TILED FUSED: SECOND MLP LAYER
// =====================================================

__global__ void tiledLayer2(
    const float* H1,
    const float* W2,
    const float* b2,
    float* Y
) {
    __shared__ float tileH[TILE][TILE];
    __shared__ float tileW[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;

    float sum = 0.0f;

    for (int t = 0; t < (H + TILE - 1) / TILE; t++) {

        int hCol = t * TILE + threadIdx.x;
        int wRow = t * TILE + threadIdx.y;

        // Load hidden activation tile
        if (row < B && hCol < H) {
            tileH[threadIdx.y][threadIdx.x] =
                H1[row * H + hCol];
        }
        else {
            tileH[threadIdx.y][threadIdx.x] = 0.0f;
        }

        // Load second weight tile
        if (wRow < H && col < O) {
            tileW[threadIdx.y][threadIdx.x] =
                W2[wRow * O + col];
        }
        else {
            tileW[threadIdx.y][threadIdx.x] = 0.0f;
        }

        __syncthreads();

        // Multiply and accumulate
        for (int k = 0; k < TILE; k++) {
            sum += tileH[threadIdx.y][k] *
                   tileW[k][threadIdx.x];
        }

        __syncthreads();
    }

    // Fused second bias
    if (row < B && col < O) {
        Y[row * O + col] = sum + b2[col];
    }
}

// =====================================================
// MAIN PROGRAM
// =====================================================

int main() {

    std::cout << "====================================\n";
    std::cout << " TILED TRANSFORMER MLP BENCHMARK\n";
    std::cout << "====================================\n";

    const int sizeX = B * D;
    const int sizeW1 = D * H;
    const int sizeW2 = H * O;
    const int sizeH = B * H;
    const int sizeY = B * O;

    std::vector<float> X(sizeX);
    std::vector<float> W1(sizeW1);
    std::vector<float> W2(sizeW2);
    std::vector<float> b1(H);
    std::vector<float> b2(O);

    std::vector<float> baselineOutput(sizeY);
    std::vector<float> tiledOutput(sizeY);

    // Initialize identical input data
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

    // Allocate GPU memory
    float *d_X, *d_W1, *d_W2;
    float *d_b1, *d_b2;
    float *d_Hbase, *d_Htile;
    float *d_Ybase, *d_Ytile;

    CUDA_CHECK(cudaMalloc(&d_X, sizeX * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W1, sizeW1 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W2, sizeW2 * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&d_b1, H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b2, O * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&d_Hbase, sizeH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Htile, sizeH * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&d_Ybase, sizeY * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Ytile, sizeY * sizeof(float)));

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

    dim3 block(TILE, TILE);
    dim3 grid1((H + TILE - 1) / TILE,
               (B + TILE - 1) / TILE);

    dim3 grid2((O + TILE - 1) / TILE,
               (B + TILE - 1) / TILE);

    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // =================================================
    // WARM-UP
    // =================================================

    std::cout << "\nWarming up GPU...\n";

    for (int i = 0; i < WARMUP; i++) {

        baselineLayer1<<<blocksH, THREADS>>>(
            d_X, d_W1, d_b1, d_Hbase
        );

        baselineLayer2<<<blocksY, THREADS>>>(
            d_Hbase, d_W2, d_b2, d_Ybase
        );

        tiledLayer1<<<grid1, block>>>(
            d_X, d_W1, d_b1, d_Htile
        );

        tiledLayer2<<<grid2, block>>>(
            d_Htile, d_W2, d_b2, d_Ytile
        );
    }

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // =================================================
    // BASELINE BENCHMARK
    // =================================================

    std::cout << "Benchmarking fused baseline...\n";

    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < ITERATIONS; i++) {

        baselineLayer1<<<blocksH, THREADS>>>(
            d_X, d_W1, d_b1, d_Hbase
        );

        baselineLayer2<<<blocksY, THREADS>>>(
            d_Hbase, d_W2, d_b2, d_Ybase
        );
    }

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float baselineTotal = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(
        &baselineTotal, start, stop
    ));

    float baselineAverage = baselineTotal / ITERATIONS;

    // =================================================
    // TILED BENCHMARK
    // =================================================

    std::cout << "Benchmarking tiled implementation...\n";

    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < ITERATIONS; i++) {

        tiledLayer1<<<grid1, block>>>(
            d_X, d_W1, d_b1, d_Htile
        );

        tiledLayer2<<<grid2, block>>>(
            d_Htile, d_W2, d_b2, d_Ytile
        );
    }

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float tiledTotal = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(
        &tiledTotal, start, stop
    ));

    float tiledAverage = tiledTotal / ITERATIONS;

    // =================================================
    // CORRECTNESS COMPARISON
    // =================================================

    CUDA_CHECK(cudaMemcpy(baselineOutput.data(), d_Ybase,
        sizeY * sizeof(float), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy(tiledOutput.data(), d_Ytile,
        sizeY * sizeof(float), cudaMemcpyDeviceToHost));

    float maxError = 0.0f;
    int mismatchCount = 0;

    for (int i = 0; i < sizeY; i++) {

        float error = fabsf(
            baselineOutput[i] - tiledOutput[i]
        );

        maxError = std::max(maxError, error);

        if (error > 1e-5f)
            mismatchCount++;
    }

    // =================================================
    // PERFORMANCE RESULTS
    // =================================================

    float speedup = baselineAverage / tiledAverage;

    float improvement =
        (baselineAverage - tiledAverage) /
        baselineAverage * 100.0f;

    std::cout << std::fixed << std::setprecision(6);

    std::cout << "\n====================================\n";
    std::cout << " TILED MLP RESULTS\n";
    std::cout << "====================================\n";

    std::cout << "Batch Size: " << B << "\n";
    std::cout << "Input Dimension: " << D << "\n";
    std::cout << "Hidden Dimension: " << H << "\n";
    std::cout << "Output Dimension: " << O << "\n";

    std::cout << "Tile Size: " << TILE << " x " << TILE << "\n";
    std::cout << "Warm-up Iterations: " << WARMUP << "\n";
    std::cout << "Measured Iterations: " << ITERATIONS << "\n";

    std::cout << "\nBaseline Average Time: "
              << baselineAverage << " ms\n";

    std::cout << "Tiled Average Time: "
              << tiledAverage << " ms\n";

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

    // Save benchmark data
    std::ofstream file("results/tiled_results.csv");

    if (file.is_open()) {
        file << "Implementation,Average Time (ms)\n";
        file << "Fused Baseline," << baselineAverage << "\n";
        file << "Tiled Fused," << tiledAverage << "\n";
        file.close();

        std::cout << "\nCSV results saved successfully!\n";
    }

    std::cout << "\nTiled MLP benchmark completed!\n";

    // Cleanup
    CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(d_W1));
    CUDA_CHECK(cudaFree(d_W2));

    CUDA_CHECK(cudaFree(d_b1));
    CUDA_CHECK(cudaFree(d_b2));

    CUDA_CHECK(cudaFree(d_Hbase));
    CUDA_CHECK(cudaFree(d_Htile));

    CUDA_CHECK(cudaFree(d_Ybase));
    CUDA_CHECK(cudaFree(d_Ytile));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return mismatchCount == 0 ? 0 : 1;
}
