# Fused CUDA Kernels for Transformer MLP Blocks

## Project Overview

This project explores GPU optimization techniques for a two-layer Transformer-style Multi-Layer Perceptron (MLP) using NVIDIA CUDA.

It focuses on reducing CUDA kernel-launch overhead and improving matrix multiplication performance through kernel fusion and shared-memory tiling.

**Note:** This project implements the MLP component of a Transformer-style architecture, not a complete Transformer or its attention mechanism.

## Objectives

1. Implement an unfused CUDA baseline for a two-layer MLP.
2. Develop fused CUDA kernels by combining compatible operations.
3. Implement shared-memory tiling for efficient matrix-data reuse.
4. Evaluate execution time, speedup, scalability, and correctness.

## MLP Computation

H = GELU(XW1 + b1)

Y = HW2 + b2

## Implementation Approaches

### 1. Unfused CUDA Baseline
Executes matrix multiplication, bias addition, and activation as separate operations. The full MLP uses five kernel launches.

### 2. Fused CUDA Implementation
Combines compatible operations within each MLP layer, reducing the full MLP from five kernel launches to two.

### 3. Tiled CUDA Implementation
Divides matrix multiplication into smaller tiles and uses GPU shared memory to reuse data efficiently.

## Technologies

- C++
- NVIDIA CUDA C++
- CUDA Runtime API
- Python
- Matplotlib
- CSV-based performance analysis

## Hardware and Software

- GPU: NVIDIA GeForce RTX 5060 Ti (16 GB)
- Compute Capability: 12.0
- CUDA Toolkit: 13.4.92
- Compiler: NVIDIA NVCC
- Development environment: Windows with Visual Studio C++ tools

## Performance Results

### Full MLP: Unfused vs Fused

| Implementation | Execution Time |
|---|---:|
| Unfused | 0.074263 ms |
| Fused | 0.062741 ms |

- Speedup: 1.18x
- Execution-time improvement: 15.52%
- Kernel launches reduced from five to two.

### Tiled Scalability Results

The following results compare the tiled implementation against the fused scalar baseline.

| Workload | Baseline (ms) | Tiled (ms) | Speedup |
|---|---:|---:|---:|
| Small | 0.066792 | 0.045170 | 1.48x |
| Medium | 0.498640 | 0.313785 | 1.59x |
| Large | 4.012482 | 2.262035 | 1.77x |

The large workload achieved approximately 1.77x speedup and 43.63% execution-time improvement.

The fusion and tiling benchmarks use different baselines and should be interpreted separately.

## Correctness Testing

The reported test configurations achieved zero maximum error and zero mismatches in the tested comparisons.

## Project Structure

- `Fused_CUDA_MLP/src/` – CUDA source code.
- `Fused_CUDA_MLP/bin/` – Compiled Windows executables.
- `Fused_CUDA_MLP/results/` – Benchmark and scalability CSV files.
- `Fused_CUDA_MLP/graphs/` – Performance graphs.
- `Fused_CUDA_MLP/evidence/` – Implementation and execution evidence.
- `Fused_CUDA_MLP/report/` – Report and presentation folders.
- `Fused_CUDA_MLP/generate_graphs.py` – Script for generating performance graphs.
- `screenshots/` – Screenshots documenting the project implementation, testing, and results.

## Conclusion

The project demonstrates how CUDA kernel fusion and shared-memory tiling can improve the execution efficiency of a two-layer MLP across the tested workloads while maintaining computational correctness.

## Future Scope

- Evaluate additional tile sizes.
- Conduct more repeated benchmark trials.
- Compare against optimized libraries such as cuBLAS.
- Extend the optimization experiments to larger Transformer components.
