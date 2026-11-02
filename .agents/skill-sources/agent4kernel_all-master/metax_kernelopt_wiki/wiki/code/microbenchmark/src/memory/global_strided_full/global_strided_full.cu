#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <tuple>

#include "cudaDeviceQuery.h"

typedef uint64_t DataType;

constexpr int kIter = 2048;
constexpr int kWarpPerBlock = 16;
constexpr int kMaxOffset = 0;
constexpr int kMaxStride = 32;

// Each block access separate subarray to avoid sharing in L2 Cache
__global__ void mem_bw(DataType *array, DataType *sink, int offset = 0, int stride = 1) {
  // thread index
  uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  DataType temp = 0;
  for(int iter = 0; iter < kIter; iter++)
  {
    temp += array[(iter * blockDim.x * gridDim.x + tid) * stride + offset];
  }
  // Trick compiler not to eliminate LDG, while avoiding uncessary writes.
  if (tid > kWarpSize * kWarpPerBlock) 
  {
    sink[tid] = temp;
  }
}

int main() {

  initializeDeviceProp(0);
  // const int BlockNum = gDeviceParams.NumSM;
    const int BlockNum = 1;
  const int ThreadsPerBlock = kWarpPerBlock * kWarpSize;
  uint64_t total_byte = BlockNum * ThreadsPerBlock * sizeof(DataType) * kIter * kMaxStride + kMaxOffset;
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
  // Warpup
  mem_bw<<<BlockNum, ThreadsPerBlock>>>(posArray_g, sink_g);

  int offset = 0;
  int stride = 1;
  
  printf("Stride, Offset, BW(GB/s), percent\n");
  // Measure time with different offset and stride = 1;
  stride = 1;
  for(offset = 0; offset < kMaxOffset; offset++) {
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    mem_bw<<<BlockNum, ThreadsPerBlock>>>(posArray_g, sink_g, offset, stride);
    checkGPUErrors(cudaPeekAtLastError());
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    float bw_sec = footprint_MByte / milliseconds;
    float max_bw = (float)2 * gDeviceParams.MemFrequency / 1000 * gDeviceParams.MemBitWidth / 8;
    float percent = bw_sec / max_bw * 100;
    printf("%d, %d, %f, %f\n", stride, offset, bw_sec, percent);
  }

  offset = 0;
  for(stride = 1; stride <= kMaxStride; stride++) {
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    mem_bw<<<BlockNum, ThreadsPerBlock>>>(posArray_g, sink_g, offset, stride);
    checkGPUErrors(cudaPeekAtLastError());
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    float bw_sec = footprint_MByte / milliseconds;
    float max_bw = (float)2 * gDeviceParams.MemFrequency / 1000 * gDeviceParams.MemBitWidth / 8;
    float percent = bw_sec / max_bw * 100;
    printf("%d, %d, %f, %f\n", stride, offset, bw_sec, percent);
  }

  checkGPUErrors(cudaFree(posArray_g));
  checkGPUErrors(cudaFree(sink_g));
  return 0;
}