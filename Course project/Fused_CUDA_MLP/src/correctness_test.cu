
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cuda_runtime.h>

#define B 128
#define D 256
#define H 512
#define THREADS 256

#define CUDA_CHECK(call)                                      \
do {                                                          \
    cudaError_t err = call;                                   \
    if (err != cudaSuccess) {                                  \
        std::cerr << "CUDA Error: "                           \
                  << cudaGetErrorString(err) << std::endl;    \
        return 1;                                             \
    }                                                         \
} while (0)

// Unfused: Matrix multiplication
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

// Unfused: Bias addition
__global__ void biasAdd(
    float* Z,
    const float* bias
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < B * H) {
        Z[idx] += bias[idx % H];
    }
}

// Unfused: GELU
__global__ void geluActivation(float* Z) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < B * H) {
        float x = Z[idx];

        float inner = 0.7978845608f *
            (x + 0.044715f * x * x * x);

        Z[idx] = 0.5f * x * (1.0f + tanhf(inner));
    }
}

// Fused: Matrix multiplication + Bias + GELU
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
    std::cout << " CUDA KERNEL CORRECTNESS TEST\n";
    std::cout << "====================================\n";

    const int inputSize = B * D;
    const int weightSize = D * H;
    const int outputSize = B * H;

    std::vector<float> h_X(inputSize);
    std::vector<float> h_W(weightSize);
    std::vector<float> h_bias(H);

    std::vector<float> h_unfused(outputSize);
    std::vector<float> h_fused(outputSize);

    // Same input data for both implementations
    for (int i = 0; i < inputSize; i++)
        h_X[i] = 0.01f * sinf(i * 0.01f);

    for (int i = 0; i < weightSize; i++)
        h_W[i] = 0.01f * cosf(i * 0.01f);

    for (int i = 0; i < H; i++)
        h_bias[i] = 0.001f * i;

    // GPU memory allocation
    float *d_X, *d_W, *d_bias;
    float *d_unfused, *d_fused;

    CUDA_CHECK(cudaMalloc(&d_X, inputSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W, weightSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bias, H * sizeof(float)));

    CUDA_CHECK(cudaMalloc(&d_unfused, outputSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_fused, outputSize * sizeof(float)));

    // Copy inputs to GPU
    CUDA_CHECK(cudaMemcpy(d_X, h_X.data(),
        inputSize * sizeof(float), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_W, h_W.data(),
        weightSize * sizeof(float), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(),
        H * sizeof(float), cudaMemcpyHostToDevice));

    int blocks = (outputSize + THREADS - 1) / THREADS;

    // Execute unfused implementation
    matrixMultiply<<<blocks, THREADS>>>(d_X, d_W, d_unfused);
    biasAdd<<<blocks, THREADS>>>(d_unfused, d_bias);
    geluActivation<<<blocks, THREADS>>>(d_unfused);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Execute fused implementation
    fusedMLPKernel<<<blocks, THREADS>>>(
        d_X, d_W, d_bias, d_fused
    );

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Copy results to CPU
    CUDA_CHECK(cudaMemcpy(h_unfused.data(), d_unfused,
        outputSize * sizeof(float), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy(h_fused.data(), d_fused,
        outputSize * sizeof(float), cudaMemcpyDeviceToHost));

    // Compare every output element
    float maxError = 0.0f;
    double sumSquaredError = 0.0;

    int mismatchCount = 0;
    const float tolerance = 1e-5f;

    for (int i = 0; i < outputSize; i++) {

        float error = fabsf(h_unfused[i] - h_fused[i]);

        maxError = std::max(maxError, error);

        sumSquaredError +=
            static_cast<double>(error) * error;

        if (error > tolerance) {
            mismatchCount++;
        }
    }

    double rmse = sqrt(sumSquaredError / outputSize);

    std::cout << "\nTest Configuration:\n";
    std::cout << "Batch Size: " << B << "\n";
    std::cout << "Input Dimension: " << D << "\n";
    std::cout << "Hidden Dimension: " << H << "\n";

    std::cout << "\nTotal Elements Compared: "
              << outputSize << "\n";

    std::cout << "Maximum Absolute Error: "
              << maxError << "\n";

    std::cout << "RMSE: " << rmse << "\n";

    std::cout << "Tolerance: " << tolerance << "\n";

    std::cout << "Mismatched Elements: "
              << mismatchCount << "\n";

    if (mismatchCount == 0) {
        std::cout << "\nRESULT: PASS\n";
        std::cout << "Fused and unfused outputs match "
                  << "within tolerance.\n";
    }
    else {
        std::cout << "\nRESULT: FAIL\n";
        std::cout << "Numerical differences detected.\n";
    }

    // Release GPU memory
    CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(d_W));
    CUDA_CHECK(cudaFree(d_bias));
    CUDA_CHECK(cudaFree(d_unfused));
    CUDA_CHECK(cudaFree(d_fused));

    return mismatchCount == 0 ? 0 : 1;
}
