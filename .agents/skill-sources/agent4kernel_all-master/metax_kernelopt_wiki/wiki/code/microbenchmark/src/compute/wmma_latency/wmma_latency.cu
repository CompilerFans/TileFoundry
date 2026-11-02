#include <algorithm>
#include <cuda.h>
#include <mma.h>
#include <iostream>

#include "cudaDeviceQuery.h"

// constexpr int kWarpSize = 64;
constexpr int kIter = 2048;

// Define the tile size for WMMA
constexpr int WMMA_M = 16;
constexpr int WMMA_N = 16;
constexpr int WMMA_K = 16;

using namespace nvcuda;

template <class T, class R>
__global__ void wmma_latency(uint64_t *duration, R *res) {
  int gid = blockIdx.x * blockDim.x + threadIdx.x;

  wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, T, wmma::row_major> a_frag;
  wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, T, wmma::col_major> b_frag;
  wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, R> c_frag;

  // Initialize the output fragment
  wmma::fill_fragment(a_frag, 0.0f);
  wmma::fill_fragment(b_frag, 0.0f);
  wmma::fill_fragment(c_frag, 0.0f);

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
  
  if (gid > blockDim.x) {
    wmma::store_matrix_sync(res, c_frag, 16, wmma::mem_row_major);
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
  wmma_latency<T, R><<<1, num_threads>>>(duration_g, res_g);
  checkGPULastErrors();

  checkGPUErrors(cudaMemcpy(duration, duration_g, num_threads * sizeof(uint64_t),
                       cudaMemcpyDeviceToHost));

  float wmma;
  uint64_t total_time = duration[0];
  wmma = ((float)(total_time)) / ((float)(kIter));

  std::cout << "wmma latency = " << wmma << "(clk)\n";
  std::cout << "Total Clk number = " << total_time << "\n";

  return wmma;
}

int main() {

  initializeDeviceProp(0);
  std::cout << "FP16 operand, FP32 accumalte:\n";
  wmma_lat<half, float>();
}