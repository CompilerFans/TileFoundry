#include <algorithm>
#include <cuda.h>
#include <mma.h>
#include <iostream>
#include <algorithm>

#include "cudaDeviceQuery.h"

constexpr int kIter = 4096;

// Define the tile size for WMMA
constexpr int WMMA_M = 16;
constexpr int WMMA_N = 16;
constexpr int WMMA_K = 16;

using namespace nvcuda;

template <class T, class R>
__global__ void wmma_flops(uint64_t *duration, R *res) {
  int gid = blockIdx.x * blockDim.x + threadIdx.x;
  int wid = threadIdx.x / kWarpSize;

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
  // stop timing
  uint64_t stop = clock64();
  // synchronize all threads
  __syncthreads();


  
  // Trick compiler not to optimize out the mma loop
  if (gid > blockDim.x) {
    wmma::store_matrix_sync(res, c_frag, 16, wmma::mem_row_major);
  }
  // write time and data back to memory
  if(gid % kWarpSize == 0)
    duration[wid] = stop - start;
}

template <class T, class R> float wmma_flops() {

  initializeDeviceProp(0);
  const int num_threads = gDeviceParams.MaxThreadsPerBlock;
  const int num_warps = num_threads / kWarpSize;
  uint64_t *duration = (uint64_t *)malloc(num_warps * sizeof(uint64_t));
  R *res = (R *)malloc(num_threads * sizeof(R));
  uint64_t *duration_g;
  R *res_g;
  checkGPUErrors(cudaMalloc(&duration_g, num_warps * sizeof(uint64_t)));
  checkGPUErrors(cudaMalloc(&res_g, num_threads * sizeof(R)));

// warmup
  cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    float milliseconds = 0;

    cudaEventRecord(start);
wmma_flops<T, R><<<1, num_threads>>>(duration_g, res_g);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);
    std::cout << "warmup kernel time = " << milliseconds * 1000 << " us\n";
cudaDeviceSynchronize();


    cudaEventRecord(start);
  wmma_flops<T, R><<<1, num_threads>>>(duration_g, res_g);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);
    std::cout << "kernel time = " << milliseconds * 1000 << " us\n";

  checkGPULastErrors();

  checkGPUErrors(cudaMemcpy(duration, duration_g, num_warps * sizeof(uint64_t),
                       cudaMemcpyDeviceToHost));

  uint64_t total_time = *std::max_element(&duration[0], &duration[num_warps]);
//   uint64_t total_time = duration[0];
  float wmma_bw = ((float)(2 * kIter * WMMA_M * WMMA_N * WMMA_K * num_warps)) / (float)total_time;
  std::cout << "wmma flops = " << wmma_bw << "(FLOP/AP/cycle)\n";
  std::cout << "Total Clk number = " << total_time << "\n";

  std::cout << "duration = ";
  for(int i = 0; i < num_warps; ++i) {
    std::cout << duration[i] << " ";
  }
  std::cout << "\n";

  return wmma_bw;
}

int main() {

  initializeDeviceProp(0);
  std::cout << "FP16 operand, FP32 accumalte:\n";
  wmma_flops<half, float>();
}