#include <cuda.h>
#include <mma.h>
#include <iostream>

#include "cudaDeviceQuery.h"

using namespace nvcuda;

// Define the tile size for WMMA
const int WMMA_M = 16;
const int WMMA_N = 16;
const int WMMA_K = 16;

constexpr int MATRIX_M = 1024;
constexpr int MATRIX_N = 1024;
constexpr int MATRIX_K = 1024;

constexpr int kIter = 4096;
// // Kernel to stress a single Tensor Core SM
// __global__ void tensorCoreStressKernel(half *c) {
    
//     // Declare the fragments
//     wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag;
//     wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag;
//     wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;

//     // Initialize the fragments directly
//     wmma::fill_fragment(a_frag, half(1.0f));
//     wmma::fill_fragment(b_frag, half(0.0f));
//     wmma::fill_fragment(c_frag, 0.0f);

//     // Run mma_sync multiple times to increase workload
//     for (int i = 0; i < 100; ++i) {
//         wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
//     }
    

//     // // Optional: Store the result to global memory (not required for performance measurement)
//     // // Store the result
//     wmma::store_matrix_sync(c, c_frag, MATRIX_N, wmma::mem_row_major);
// }

// int main() {
//     half *d_c;
//     cudaMalloc(&d_c, MATRIX_M * MATRIX_N * sizeof(half));

//     // Only one block to ensure execution on a single SM
//     dim3 blockDim(32, 8); // Adjust based on your GPU's SM capabilities
//     dim3 gridDim(1, 1);   // Only one block

//     // Create CUDA events for timing
//     cudaEvent_t start, stop;
//     cudaEventCreate(&start);
//     cudaEventCreate(&stop);

//     // Launch the kernel and measure the time
//     cudaEventRecord(start);
//     tensorCoreStressKernel<<<gridDim, blockDim>>>(d_c);
//     cudaEventRecord(stop);

//     // Wait for the kernel to finish
//     cudaEventSynchronize(stop);

//     // Calculate the elapsed time
//     float milliseconds = 0;
//     cudaEventElapsedTime(&milliseconds, start, stop);

//     // Calculate FLOPS
//     double flops = (2.0 * 100 * 16 * 16 * 16) / (milliseconds * 1000.0 * 1000.0 * 1000.0);
//     std::cout << "Performance: " << flops << " TFLOPS" << std::endl;
// }



// CUDA Kernel
__global__ void matrixMultiplyWmma(half *a, half *b, half *c) {
    // Declare shared memory for matrices
    // __shared__ half Asub[WMMA_M][WMMA_K];
    // __shared__ half Bsub[WMMA_K][WMMA_N];

    // Define WMMA fragments
    wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, half> c_frag;

    // Initialize the output fragment
    wmma::fill_fragment(a_frag, 0.0f);
    wmma::fill_fragment(b_frag, 0.0f);
    wmma::fill_fragment(c_frag, 0.0f);

    // Perform matrix multiplication
    // for (int k = 0; k < WMMA_K; ++k) {
    //     Asub[threadIdx.y][k] = a[threadIdx.y * MATRIX_K + k];
    //     Bsub[k][threadIdx.x] = b[k * MATRIX_N + threadIdx.x];
    // }
    __syncthreads();

    // wmma::load_matrix_sync(a_frag, Asub[0], WMMA_K);
    // wmma::load_matrix_sync(b_frag, Bsub[0], WMMA_N);
    for (int i = 0; i < kIter; i++)
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

    // Store the result
    wmma::store_matrix_sync(c, c_frag, MATRIX_N, wmma::mem_row_major);
}

int main() {
    initializeDeviceProp(0);
    // Allocate memory for matrices in host memory
    half *h_a, *h_b, *h_c;
    cudaMallocHost(&h_a, MATRIX_M * MATRIX_K * sizeof(half));
    cudaMallocHost(&h_b, MATRIX_K * MATRIX_N * sizeof(half));
    cudaMallocHost(&h_c, MATRIX_M * MATRIX_N * sizeof(half));

    // Initialize matrices with random FP16 values
    // ... Initialize h_a and h_b ...

    // Allocate memory for matrices in device memory
    half *d_a, *d_b, *d_c;
    cudaMalloc(&d_a, MATRIX_M * MATRIX_K * sizeof(half));
    cudaMalloc(&d_b, MATRIX_K * MATRIX_N * sizeof(half));
    cudaMalloc(&d_c, MATRIX_M * MATRIX_N * sizeof(half));


    // Define grid and block dimensions
    dim3 blockDim(WMMA_M, WMMA_N);
    dim3 gridDim(MATRIX_M / WMMA_M, MATRIX_N / WMMA_N);

    // Create CUDA events for timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Launch the kernel and measure the time
    cudaEventRecord(start);
    matrixMultiplyWmma<<<1, gDeviceParams.MaxThreadsPerBlock>>>(d_a, d_b, d_c);
    cudaEventRecord(stop);

    // Wait for the kernel to finish
    cudaEventSynchronize(stop);

    // Calculate the elapsed time
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    // Calculate FLOPS
    double flops = (2.0 * WMMA_M * WMMA_N * WMMA_K * kIter) / (milliseconds * 1000.0 * gDeviceParams.CoreFrequency);
    std::cout << "FP16  Per AP: " << flops << " FLOP/cycle" << std::endl;

    // Cleanup
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    cudaFreeHost(h_a);
    cudaFreeHost(h_b);
    cudaFreeHost(h_c);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}