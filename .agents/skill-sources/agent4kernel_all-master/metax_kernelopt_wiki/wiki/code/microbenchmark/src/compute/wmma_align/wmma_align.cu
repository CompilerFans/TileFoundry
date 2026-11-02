#include <algorithm>
#include <cuda.h>
#include <mma.h>
#include <iostream>

#include "cudaDeviceQuery.h"

constexpr int kWarpSize = 32;
constexpr int kIter = 2048;

// Define the tile size for WMMA
constexpr int WMMA_M = 16;
constexpr int WMMA_N = 8;
constexpr int WMMA_K = 8;

using namespace nvcuda;

template <class T, class R>
__global__ void wmma_test(uint64_t *duration, R *res) {
  int gid = blockIdx.x * blockDim.x + threadIdx.x;

  wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, T, wmma::row_major> a_frag;
  wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, T, wmma::col_major> b_frag;
  wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, R> c_frag;

  // Initialize the fragments with specific values
  for (int i = 0; i < a_frag.num_elements; ++i) {
    if (i == 0 || i == 2) {
      a_frag.x[i] = __float2half(65504.0f);  // Max positive value for FP16
      b_frag.x[i] = __float2half(65504.0f);  // Max positive value for FP16
    } else if (i == 1 || i == 3) {
      a_frag.x[i] = __float2half(-65504.0f); // Max negative value for FP16
      b_frag.x[i] = __float2half(65504.0f);  // Max positive value for FP16
    } else {
      a_frag.x[i] = __float2half(0.0f);
      b_frag.x[i] = __float2half(0.0f);
    }
  }

  wmma::fill_fragment(c_frag, 1e-23f); // Initialize with small positive value

  __syncthreads();

  // start timing
  uint64_t start = clock64();

  for (int j = 0; j < kIter; ++j) {
    wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
  }

  // synchronize all threads
  __syncthreads();

  // stop timing
  uint64_t stop = clock64();
  
  if (gid == 0) {
    wmma::store_matrix_sync(res, c_frag, WMMA_M, wmma::mem_row_major);
  }
  // write time and data back to memory
  duration[gid] = stop - start;
}

template <class T, class R> float wmma_lat() {

  initializeDeviceProp(0);
  const int num_threads = kWarpSize;
  uint64_t *duration = (uint64_t *)malloc(num_threads * sizeof(uint64_t));
  R *res = (R *)malloc(num_threads * sizeof(R));
  uint64_t *duration_g;
  R *res_g;
  checkGPUErrors(cudaMalloc(&duration_g, num_threads * sizeof(uint64_t)));
  checkGPUErrors(cudaMalloc(&res_g, num_threads * sizeof(R)));
  wmma_test<T, R><<<1, num_threads>>>(duration_g, res_g);
  checkGPULastErrors();

  checkGPUErrors(cudaMemcpy(duration, duration_g, num_threads * sizeof(uint64_t),
                       cudaMemcpyDeviceToHost));
  checkGPUErrors(cudaMemcpy(res, res_g, num_threads * sizeof(R),
                       cudaMemcpyDeviceToHost));

  float wmma;
  uint64_t total_time = duration[0];
  wmma = ((float)(total_time)) / ((float)(kIter));

  std::cout << "wmma latency = " << wmma << "(clk)\n";
  std::cout << "Total Clk number = " << total_time << "\n";

  // Output the result
  std::cout << "Result: " << res[0] << "\n";

  return wmma;
}

int main() {

  initializeDeviceProp(0);
  std::cout << "FP16 operand, FP32 accumulate:\n";
  wmma_lat<half, float>();
}
