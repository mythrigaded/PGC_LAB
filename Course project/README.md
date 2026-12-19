# Fused CUDA Kernels for Transformer MLP Blocks

## Project Overview

This project focuses on improving the computational efficiency of a two-layer Transformer-style Multi-Layer Perceptron (MLP) using NVIDIA CUDA.

The implementation explores CUDA kernel fusion and shared-memory tiling to reduce unnecessary kernel launches, minimize intermediate global-memory transfers, and improve matrix multiplication performance.

**Note:** This project implements the MLP component of a Transformer-style architecture. It does not implement a complete Transformer or its attention mechanism.

## Problem Statement

Separate execution of matrix multiplication, bias addition, and activation functions can introduce additional CUDA kernel launches and intermediate global-memory accesses.

This project investigates optimized CUDA implementations to reduce such overhead and improve execution performance while maintaining computational correctness.

## Objectives

1. Implement an unfused CUDA baseline for a two-layer MLP.
2. Develop fused CUDA kernels by combining compatible operations.
3. Implement shared-memory tiling for efficient matrix-data reuse.
4. Evaluate execution time, speedup, scalability, and output correctness across different workloads.

## MLP Computation

The project implements the following two-layer MLP:

H = GELU(XW1 + b1)

Y = HW2 + b2

Where:
- X represents the input matrix.
- W1 and W2 represent weight matrices.
- b1 and b2 represent bias vectors.
- GELU is the activation function.
- H is the hidden-layer output.
- Y is the final output.

## Implementation Approaches

### 1. Unfused CUDA Baseline
The MLP operations are executed as separate CUDA kernels. The full two-layer implementation uses five kernel launches.

### 2. Fused CUDA Implementation
Compatible operations within each MLP layer are combined into a single kernel. The full two-layer implementation uses two kernel launches instead of five.

### 3. Tiled CUDA Implementation
Matrix multiplication is divided into smaller tiles. These tiles are loaded into fast shared memory and reused by threads within a CUDA block.

The tiled implementation uses shared-memory tiling for both MLP layers.

## Technologies Used

- C++
- NVIDIA CUDA C++
- CUDA Runtime API
- GPU parallel computing
- Shared memory
- Matrix multiplication
- Python
- Matplotlib
- CSV-based performance analysis

## Hardware and Software Environment

- GPU: NVIDIA GeForce RTX 5060 Ti
- GPU Memory: 16 GB
- Compute Capability: 12.0
- CUDA Toolkit: 13.4.92
- Compiler: NVIDIA NVCC
- Development Environment: Windows with Visual Studio C++ tools

## Performance Results

### Full MLP: Unfused vs Fused

| Implementation | Execution Time |
|---|---:|
| Unfused MLP | 0.074263 ms |
| Fused MLP | 0.062741 ms |

- Speedup: 1.18x
- Execution-time improvement: 15.52%
- Kernel launches reduced from 5 to 2.

### Tiled Scalability Evaluation

The following results compare the tiled implementation against the fused scalar baseline.

| Workload | Baseline (ms) | Tiled (ms) | Speedup |
|---|---:|---:|---:|
| Small | 0.066792 | 0.045170 | 1.48x |
| Medium | 0.498640 | 0.313785 | 1.59x |
| Large | 4.012482 | 2.262035 | 1.77x |

The large workload achieved approximately 1.77x speedup, with a 43.63% execution-time improvement.

**Note:** The full MLP fusion benchmark and tiled scalability benchmark use different baselines and should be interpreted separately.

## Correctness Testing

The implementations were tested by comparing their outputs.

The recorded test configurations reported:
- Zero maximum error in the tested comparisons.
- Zero mismatches.
- Successful correctness checks.

These results apply to the tested configurations.

## Project Folder Contents

### Fused_CUDA_MLP.zip

Contains the complete implementation:

- `src/` – CUDA source files.
  - `hello.cu` – GPU detection and CUDA initialization.
  - `mlp_baseline.cu` – Unfused baseline implementation.
  - `mlp_fused.cu` – Fused CUDA implementation.
  - `full_mlp.cu` – Complete two-layer MLP implementation.
  - `tiled_mlp.cu` – Shared-memory tiled MLP implementation.
  - `tiled_mlp_backup.cu` – Backup tiled implementation.
  - `benchmark.cu` – Performance benchmarking.
  - `correctness_test.cu` – Output correctness testing.

- `bin/` – Compiled Windows executable files.
- `results/` – CSV performance results.
- `graphs/` – Execution-time, speedup, and improvement graphs.
- `evidence/` – Screenshots documenting implementation and testing.
- `generate_graphs.py` – Python script used to generate performance graphs.

### screenshots.zip

Contains 18 screenshots documenting:
- GPU detection and initial CUDA execution.
- Unfused and fused kernel execution.
- Correctness testing.
- Performance benchmarking.
- Full MLP execution.
- Shared-memory tiled matrix multiplication.
- Tile-size experiments.
- Medium and large scalability tests.
- Performance graphs.

## Expected Outcomes

The project demonstrates how CUDA kernel fusion can reduce kernel-launch overhead and how shared-memory tiling can improve data reuse during matrix multiplication.

The measured results show improved execution performance across the tested workloads while maintaining output correctness in the reported tests.

## Future Scope

- Explore additional tile sizes and configurations.
- Perform more repeated benchmark trials.
- Compare implementations with optimized CUDA libraries such as cuBLAS.
- Extend optimization experiments to larger Transformer components.

## Conclusion

This project explores GPU optimization techniques for a two-layer Transformer-style MLP using CUDA. By implementing unfused, fused, and shared-memory tiled approaches, it evaluates the effect of kernel fusion and data reuse on execution performance and correctness.

