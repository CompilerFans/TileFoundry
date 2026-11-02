// Measture effective global bandwidth given 1 AP.
// Each thread access a different subarray to avoid sharing in L1 Cache.
// Use clock() to measure time to avoid interference of kernel launch.

#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <tuple>
#include <algorithm>

#include "cudaDeviceQuery.h"

typedef uint64_t DataType;

constexpr int kIter = 2048;
constexpr int kWarpPerBlock = 32;
constexpr int kMaxStride = 32;

// Each block access separate subarray to avoid sharing in L2 Cache
__global__ void mem_bw(DataType *array, DataType *sink, uint64_t *start, uint64_t *stop, int offset = 0, int stride = 1) {
  // thread index
  uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  DataType temp = 0;
  __syncthreads();
  uint64_t start_time = clock();
  for(int iter = 0; iter < kIter; iter++)
  {
    temp += array[(iter * blockDim.x * gridDim.x + tid) * stride + offset];
  }
  __syncthreads();
  uint64_t stop_time = clock();
  // Trick compiler not to eliminate LDG, while avoiding uncessary writes.
  if (tid > blockDim.x * gridDim.x) 
  {
    sink[tid] = temp;
  }
  if (tid % kWarpSize == 0) 
  {
    start[tid / kWarpSize] = start_time;
    stop[tid / kWarpSize] = stop_time;
  }
}

// 4-way parallel. Each block access separate subarray to avoid sharing in L2 Cache
__global__ void mem_bw_4(DataType *array, DataType *sink, uint64_t *start, uint64_t *stop, int offset = 0, int stride = 1) {
  // thread index
  uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  DataType temp0 = 0, temp1 = 0, temp2 = 0, temp3 = 0;
  DataType sum0 = 0, sum1 = 0, sum2 = 0, sum3 = 0;
  __syncthreads();
  uint64_t start_time = clock();
  // #pragma unroll 4
  for(int iter = 0; iter < kIter; iter = iter + 4)
  {
    temp0 = array[((iter + 0) * blockDim.x * gridDim.x + tid) * stride + offset];
    temp1 = array[((iter + 1) * blockDim.x * gridDim.x + tid) * stride + offset];
    temp2 = array[((iter + 2) * blockDim.x * gridDim.x + tid) * stride + offset];
    temp3 = array[((iter + 3) * blockDim.x * gridDim.x + tid) * stride + offset];
    sum0 += temp0;
    sum1 += temp1;
    sum2 += temp2;
    sum3 += temp3;
  }
  __syncthreads();
  uint64_t stop_time = clock();
  // Trick compiler not to eliminate LDG, while avoiding uncessary writes.
  if (tid > blockDim.x * gridDim.x) 
  {
    sink[tid] = sum0+sum1+sum2+sum3;
  }
  if (tid % kWarpSize == 0) 
  {
    start[tid / kWarpSize] = start_time;
    stop[tid / kWarpSize] = stop_time;
  }
}


int main() {

  initializeDeviceProp(0);
  const int BlockNum = 1;
  const int ThreadsPerBlock = kWarpPerBlock * kWarpSize;
  uint64_t total_byte = BlockNum * ThreadsPerBlock * sizeof(DataType) * kIter * kMaxStride;
  float total_Mbyte = (float)total_byte / 1024 / 1024;
  printf("BlockNum, ThreadsPerBlock: %d, %d\n", BlockNum, ThreadsPerBlock);
// memory footprint of the kernel
  float footprint_MByte = (float)BlockNum * ThreadsPerBlock * sizeof(DataType) * kIter / 1024 / 1024;
  printf("Memory Footprint = %f (MB)\n", footprint_MByte);

  DataType *posArray_g;
  checkGPUErrors(cudaMalloc(&posArray_g, total_byte));
  checkGPUErrors(cudaMemset(posArray_g, 0, total_byte));
  DataType *sink_g;
  checkGPUErrors(cudaMalloc(&sink_g, kWarpSize * sizeof(DataType)));
  uint64_t *start_g, *stop_g;
    checkGPUErrors(cudaMalloc(&start_g, kWarpPerBlock * sizeof(uint64_t)));
    checkGPUErrors(cudaMalloc(&stop_g, kWarpPerBlock * sizeof(uint64_t)));
    uint64_t *start_h = (uint64_t *)malloc(kWarpPerBlock * sizeof(uint64_t));
    uint64_t *stop_h = (uint64_t *)malloc(kWarpPerBlock * sizeof(uint64_t));
  // Warpup
  mem_bw<<<BlockNum, ThreadsPerBlock>>>(posArray_g, sink_g, start_g, stop_g);
  
  printf("Stride, milliseconds_event, milliseconds_clock, BW(GB/s)\n");

  int offset = 0;
  for(int stride = 1; stride <= kMaxStride; stride++) {
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    mem_bw<<<BlockNum, ThreadsPerBlock>>>(posArray_g, sink_g, start_g, stop_g, offset, stride);
    checkGPUErrors(cudaPeekAtLastError());
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds_event = 0;
    cudaEventElapsedTime(&milliseconds_event, start, stop);
    checkGPUErrors(cudaMemcpy(start_h, start_g, kWarpPerBlock * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    checkGPUErrors(cudaMemcpy(stop_h, stop_g, kWarpPerBlock * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    uint64_t min_start = *std::min_element(start_h, start_h + kWarpPerBlock);
    uint64_t max_stop = *std::max_element(stop_h, stop_h + kWarpPerBlock);
    float milliseconds_clock = (float)(max_stop - min_start) / (gDeviceParams.CoreFrequency * 1000);
    float bw_sec = footprint_MByte / milliseconds_clock;
    printf("%d, %f, %f, %f\n", stride, milliseconds_event, milliseconds_clock, bw_sec);
  }

  checkGPUErrors(cudaFree(posArray_g));
  checkGPUErrors(cudaFree(sink_g));
    checkGPUErrors(cudaFree(start_g));
    checkGPUErrors(cudaFree(stop_g));
    free(start_h);
    free(stop_h);
  return 0;
}